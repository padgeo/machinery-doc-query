use crate::{
    ai::{
        azure_chat::AzureChatProvider,
        azure_provider::{AzureOpenAiProvider, DEFAULT_REQUEST_TIMEOUT},
        hash_provider::HashProvider,
        local_provider::LocalProvider,
        provider::{ChatProvider, Provider},
        retry::RetryPolicy,
    },
    chunk::{ChunkOptions, RetrievedChunk},
    config::{AppConfig, AzureUse, problems},
    doctor::{self, Check, Report},
    ingest,
    query::{answer_from_chunks, run},
    render::{render_answer, render_chunks},
    vector_store::qdrant::QdrantStore,
};
use anyhow::{Context, Error, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum, value_parser};
use std::{fmt::Display, path::PathBuf};

const DEFAULT_BATCH_SIZE: u16 = 96;
const HASH_CHAT_ERR_MSG: &str =
    "Note: the hash provider has no chat model, so the passages are shown instead of an answer.";

#[derive(ValueEnum, Clone, Debug)]
pub enum ProviderKind {
    /// Embeddings and answers from Azure OpenAI.
    Azure,
    /// Vectors made from a hash of the text, with no model: for tests and offline use. There
    /// is no chat model either, so a query prints the passages only.
    Hash,
    /// Embeddings and answers from your own server with an OpenAI-compatible API.
    Local,
}

impl Display for ProviderKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProviderKind::Azure => f.write_str("azure"),
            ProviderKind::Hash => f.write_str("hash"),
            ProviderKind::Local => f.write_str("local"),
        }
    }
}

/// Answers questions about machinery manuals with step-by-step procedures, the warnings that
/// belong to each step and the pages they come from.
#[derive(Parser, Debug)]
#[command(name = "machinery-doc-query")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Read the PDF files in a folder and store their text in the vector database, ready to
    /// be queried.
    Ingest {
        /// Folder with the PDF files to ingest. Its subfolders are searched too.
        #[arg(short, long)]
        input_dir: PathBuf,
        /// Largest size of a passage, in bytes of text.
        #[arg(short = 's', long, default_value_t = 1500)]
        chunk_size: u16,
        /// How many bytes at the end of a passage are repeated at the start of the next one.
        #[arg(short = 'o', long, default_value_t = 200)]
        chunk_overlap: u16,
        /// Delete the collection first and build it again, instead of adding to it.
        #[arg(short, long)]
        recreate_collection: bool,
        /// How many passages are sent to the embedding provider in one request.
        #[arg(short, long, default_value_t = DEFAULT_BATCH_SIZE)]
        batch_size: u16,
        /// Not implemented yet: meant to show what would be ingested without storing anything.
        #[arg(short, long)]
        dry_run: bool,
        #[command(flatten)]
        connection: ConnectionArgs,
    },
    /// Answer a question from the ingested manuals: the steps, the warnings that belong to
    /// them and the pages they come from.
    Query {
        /// The question to answer, for example "how do I drain the boiler?".
        #[arg(value_parser = parse_question)]
        question: String,
        /// How many passages to retrieve for the answer.
        #[arg(short, long, default_value_t = 5, value_parser = value_parser!(u16).range(1..))]
        top_k: u16,
        /// Print the passages that were found instead of asking the model for an answer.
        #[arg(long)]
        retrieval_only: bool,
        #[command(flatten)]
        connection: ConnectionArgs,
    },
    /// Check the settings, Qdrant and Azure OpenAI, and say what to fix. The keys are hidden.
    Doctor {
        #[command(flatten)]
        connection: ConnectionArgs,
    },
}

// A question with nothing in it is a usage error (the usage text, exit code 2), not a
// failure after connecting to Qdrant. The question is kept exactly as it was typed.
fn parse_question(raw: &str) -> Result<String, String> {
    if raw.trim().is_empty() {
        Err("the question must not be blank".to_owned())
    } else {
        Ok(raw.to_owned())
    }
}

#[derive(Args, Debug)]
pub struct ConnectionArgs {
    /// Azure OpenAI endpoint, for example https://my-resource.openai.azure.com.
    #[arg(long, env = "AZURE_OPENAI_ENDPOINT")]
    pub endpoint: Option<String>,
    /// Azure OpenAI API key.
    #[arg(long, env = "AZURE_OPENAI_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,
    /// Azure OpenAI API version.
    #[arg(
        long,
        env = "AZURE_OPENAI_API_VERSION",
        default_value_t = String::from("2024-08-01-preview")
    )]
    pub api_version: String,
    /// Azure OpenAI deployment that makes the embeddings.
    #[arg(long, env = "AZURE_OPENAI_EMBEDDING_DEPLOYMENT")]
    pub embedding_deployment: Option<String>,
    /// Azure OpenAI deployment that writes the answers.
    #[arg(long, env = "AZURE_OPENAI_CHAT_DEPLOYMENT")]
    pub chat_deployment: Option<String>,
    /// Address of the Qdrant server, on its gRPC port.
    #[arg(
        long,
        env = "QDRANT_URL",
        default_value_t = String::from("http://localhost:6334")
    )]
    pub qdrant_url: String,
    /// API key of the Qdrant server, if it asks for one.
    #[arg(long, env = "QDRANT_API_KEY", hide_env_values = true)]
    pub qdrant_api_key: Option<String>,
    /// Qdrant collection that holds the passages.
    #[arg(
        long,
        env = "QDRANT_COLLECTION",
        default_value_t = String::from("machinery_docs")
    )]
    pub qdrant_collection: String,
    /// Length of the vectors the embedding model makes. Use the same value to ingest and to
    /// query, because the collection is created with it.
    #[arg(long, env = "EMBEDDING_DIMENSIONS", default_value_t = 1536)]
    pub embedding_dimensions: u16,
    /// Which provider to use. Query with the provider that ingested the documents, because
    /// vectors from different providers cannot be compared.
    #[arg(long, env = "EMBEDDING_PROVIDER", value_enum, default_value_t = ProviderKind::Azure)]
    pub provider_kind: ProviderKind,
    /// Seconds one request to a model, for embeddings or for an answer, may take before it
    /// counts as timed out (azure and local providers)
    #[arg(
        long,
        env = "EMBEDDING_REQUEST_TIMEOUT_SECS",
        default_value_t = DEFAULT_REQUEST_TIMEOUT.as_secs(),
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub request_timeout_secs: u64,
    /// How many times a timed out or dropped request to a model, for embeddings or for an
    /// answer, is tried (azure and local providers)
    #[arg(
        long,
        env = "EMBEDDING_MAX_ATTEMPTS",
        default_value_t = RetryPolicy::default().max_attempts,
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub max_attempts: u32,
    /// Address of your own model server, for example http://127.0.0.1:8080/v1 (local provider)
    #[arg(long, env = "LOCAL_AI_URL")]
    pub local_ai_url: Option<String>,
    /// Name of the embedding model on that server (local provider)
    #[arg(long, env = "LOCAL_EMBEDDING_MODEL")]
    pub local_embedding_model: Option<String>,
    /// Name of the chat model on that server (local provider)
    #[arg(long, env = "LOCAL_CHAT_MODEL")]
    pub local_chat_model: Option<String>,
}

pub async fn open_cli() -> Result<()> {
    dotenvy::dotenv().ok();
    let cli = Cli::parse();
    match cli.command {
        Commands::Ingest {
            input_dir,
            chunk_size,
            chunk_overlap,
            recreate_collection,
            batch_size,
            dry_run,
            connection,
        } => {
            process_ingest(
                input_dir,
                chunk_size,
                chunk_overlap,
                recreate_collection,
                batch_size,
                dry_run,
                connection,
            )
            .await
        }
        Commands::Query {
            question,
            top_k,
            connection,
            retrieval_only,
        } => process_query(question, top_k, connection, retrieval_only).await,
        Commands::Doctor { connection } => process_doctor(connection).await,
    }
}

async fn process_ingest(
    input_dir: PathBuf,
    chunk_size: u16,
    chunk_overlap: u16,
    recreate_collection: bool,
    batch_size: u16,
    // this will be used in the future
    #[allow(unused)] dry_run: bool,
    connection: ConnectionArgs,
) -> Result<(), Error> {
    let provider_kind = connection.provider_kind.clone();
    let app_config = AppConfig::new(connection, AzureUse::for_ingest(&provider_kind))?;
    let store = connect_to_qdrant(&app_config).await?;
    let collection = &app_config.qdrant_collection;
    // clippy note: converting `u16` to `usize` cannot fail
    let chunk_size = usize::from(chunk_size);
    let overlap = usize::from(chunk_overlap);
    let chunk_options = ChunkOptions {
        chunk_size,
        overlap,
    };
    let recreate = recreate_collection;

    let provider = build_provider(&provider_kind, &app_config, batch_size);
    let summary = ingest::run::<Provider>(
        &input_dir,
        &store,
        collection,
        &provider,
        batch_size.into(),
        &chunk_options,
        recreate,
    )
    .await
    .context("Ingest Error")?;
    println!("{:?}", summary);
    summary.ensure_ingested_something()?;
    Ok(())
}

fn build_provider(
    provider_kind: &ProviderKind,
    app_config: &AppConfig,
    batch_size: u16,
) -> Provider {
    match provider_kind {
        ProviderKind::Azure => Provider::Azure(Box::new(
            AzureOpenAiProvider::new(
                &app_config.azure_openai_endpoint,
                &app_config.azure_openai_api_key,
                &app_config.azure_openai_api_version,
                app_config.azure_openai_embedding_deployment.clone(),
                app_config.embedding_dimensions,
                batch_size,
            )
            .with_request_timeout(app_config.request_timeout)
            .with_retry_policy(RetryPolicy {
                max_attempts: app_config.max_attempts,
                ..Default::default()
            }),
        )),
        ProviderKind::Hash => Provider::Hash(HashProvider {
            dimensions: app_config.embedding_dimensions,
        }),
        ProviderKind::Local => Provider::Local(LocalProvider::new(
            AzureOpenAiProvider::local(
                &app_config.local_ai_url,
                app_config.local_embedding_model.clone(),
                app_config.embedding_dimensions,
                batch_size,
            )
            .with_request_timeout(app_config.request_timeout)
            .with_retry_policy(RetryPolicy {
                max_attempts: app_config.max_attempts,
                ..Default::default()
            }),
        )),
    }
}

fn build_chat_provider(provider_kind: &ProviderKind, app_config: &AppConfig) -> AzureChatProvider {
    let chat = match provider_kind {
        ProviderKind::Local => AzureChatProvider::local(
            &app_config.local_ai_url,
            app_config.local_chat_model.clone(),
        ),
        // The hash provider has no chat model: what is built for it is never asked.
        ProviderKind::Azure | ProviderKind::Hash => AzureChatProvider::new(
            &app_config.azure_openai_endpoint,
            &app_config.azure_openai_api_key,
            &app_config.azure_openai_api_version,
            app_config.azure_openai_chat_deployment.clone(),
        ),
    };
    chat.with_request_timeout(app_config.request_timeout)
        .with_retry_policy(RetryPolicy {
            max_attempts: app_config.max_attempts,
            ..Default::default()
        })
}

/// What doctor calls the two models it asks, embeddings first: the local models, or the Azure
/// deployments.
fn model_names<'a>(provider_kind: &ProviderKind, config: &'a AppConfig) -> (&'a str, &'a str) {
    match provider_kind {
        ProviderKind::Local => (&config.local_embedding_model, &config.local_chat_model),
        ProviderKind::Azure | ProviderKind::Hash => (
            &config.azure_openai_embedding_deployment,
            &config.azure_openai_chat_deployment,
        ),
    }
}

async fn process_query(
    question: String,
    top_k: u16,
    connection: ConnectionArgs,
    retrieval_only: bool,
) -> Result<()> {
    let provider_kind = connection.provider_kind.clone();
    let app_config = AppConfig::new(
        connection,
        AzureUse::for_query(&provider_kind, retrieval_only),
    )?;
    let store = connect_to_qdrant(&app_config).await?;
    let provider = build_provider(&provider_kind, &app_config, DEFAULT_BATCH_SIZE);
    let collection = &app_config.qdrant_collection;
    let chunks = run(&question, &store, collection, &provider, top_k as u64).await?;
    let chat = build_chat_provider(&provider_kind, &app_config);
    let output = query_output(&question, &chunks, &provider_kind, retrieval_only, &chat).await?;
    if let Some(note) = output.stderr {
        eprintln!("{}", note);
    }
    println!("{}", output.stdout);
    Ok(())
}

/// What a query prints: the text for stdout and, when there is something to explain, a note
/// for stderr. The note is kept off stdout so that stdout is the answer, or the passages,
/// alone.
#[derive(Debug, PartialEq)]
struct QueryOutput {
    stdout: String,
    stderr: Option<String>,
}

/// Decides what a query prints, once its passages are retrieved.
///
/// The model is asked, and its answer is the output, unless it cannot be or was not asked
/// for: the hash provider has no chat model (a note on stderr says so), and
/// `--retrieval-only` asks for the passages. The passages are printed the way the query
/// command did before there was a model: a header naming the provider, then the results.
async fn query_output<C: ChatProvider>(
    question: &str,
    chunks: &[RetrievedChunk],
    provider_kind: &ProviderKind,
    retrieval_only: bool,
    chat: &C,
) -> Result<QueryOutput> {
    match (retrieval_only, provider_kind) {
        (true, _) => Ok(QueryOutput {
            stdout: format!("Provider: {}\n{}", provider_kind, render_chunks(chunks)),
            stderr: None,
        }),
        (false, ProviderKind::Azure) | (false, ProviderKind::Local) => {
            let reply = answer_from_chunks(question, chunks, chat).await?;
            let render = render_answer(&reply);
            Ok(QueryOutput {
                stdout: render,
                stderr: None,
            })
        }
        (false, ProviderKind::Hash) => Ok(QueryOutput {
            stdout: format!("Provider: hash\n{}", render_chunks(chunks)),
            stderr: Some(HASH_CHAT_ERR_MSG.to_owned()),
        }),
    }
}

async fn process_doctor(connection: ConnectionArgs) -> Result<()> {
    let provider_kind = connection.provider_kind.clone();
    let found = problems(&connection, AzureUse::for_doctor(&provider_kind));
    let plan = doctor::plan(&found, &provider_kind);
    let mut checks = doctor::check_settings(&found, &provider_kind);

    // The problems are reported above, so the config must not stop at the first one: only the
    // Qdrant URL can stop it now. A missing model setting stays an empty string, and the plan
    // has skipped the checks that would use it.
    let config = AppConfig::new(connection, AzureUse::Nothing)
        .ok()
        .map(|mut config| {
            // doctor asks once and does not wait long for an answer
            config.request_timeout = doctor::check_timeout(&provider_kind, config.request_timeout);
            config.max_attempts = 1;
            config
        });
    checks.push(match config_for(plan.qdrant, config.as_ref()) {
        Ok(config) => doctor::check_qdrant(config).await,
        Err(reason) => Check::skipped("Qdrant", reason),
    });
    checks.push(match config_for(plan.embeddings, config.as_ref()) {
        Ok(config) => {
            let provider = build_provider(&provider_kind, config, DEFAULT_BATCH_SIZE);
            let (embedding_model, _) = model_names(&provider_kind, config);
            doctor::check_embeddings(&provider, embedding_model, &provider_kind).await
        }
        Err(reason) => Check::skipped("Embeddings", reason),
    });

    checks.push(match config_for(plan.chat, config.as_ref()) {
        Ok(config) => {
            let chat = build_chat_provider(&provider_kind, config);
            let (_, chat_model) = model_names(&provider_kind, config);
            doctor::check_chat(&chat, chat_model, &provider_kind).await
        }
        Err(reason) => Check::skipped("Chat", reason),
    });

    let report = Report { checks };
    println!("{}", report.render());
    if report.failed() > 0 {
        bail!("{}", report.summary());
    }
    Ok(())
}

fn config_for(step: doctor::Step, config: Option<&AppConfig>) -> Result<&AppConfig, &'static str> {
    match (step, config) {
        (doctor::Step::Run, Some(config)) => Ok(config),
        (doctor::Step::Skip(reason), _) => Err(reason),
        (doctor::Step::Run, None) => Err(doctor::FIX_THE_URL_FIRST),
    }
}

// Connects to Qdrant and asks it to answer, so that a stopped container is reported
// first, before anything is parsed, embedded or searched.
async fn connect_to_qdrant(app_config: &AppConfig) -> Result<QdrantStore> {
    let url = app_config.qdrant_url.as_str();
    let store = QdrantStore::connect(url, app_config.qdrant_api_key.as_deref())?;
    store
        .health_check()
        .await
        .with_context(|| format!("Cannot reach Qdrant at {url}. Is Docker running?"))?;
    Ok(store)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ai::{
            prompt::Prompt,
            provider::{EmbeddingProvider, ProviderError},
            schema::{SCHEMA_NAME, answer_schema},
        },
        answer::{Answer, AnswerStep, Source},
        chunk::Chunk,
    };
    use clap::{CommandFactory, error::ErrorKind};
    use rstest::rstest;
    use serde_json::{Value, json};
    use std::sync::Mutex;
    use std::time::Duration;
    use url::Url;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{header, method, path, query_param},
    };

    // Note: the connection flags also read real environment variables
    // (QDRANT_URL etc.), so these tests only assert on non-env arguments.
    fn parse(args: &[&str]) -> std::result::Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("machinery-doc-query").chain(args.iter().copied()))
    }

    #[test]
    fn a_subcommand_is_required() {
        assert!(parse(&[]).is_err());
    }

    #[test]
    fn unknown_flags_are_rejected() {
        let err = parse(&["ingest", "--input-dir", "pdfs", "--bogus"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnknownArgument);
    }

    #[test]
    fn ingest_requires_an_input_dir() {
        let err = parse(&["ingest"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn ingest_defaults_match_the_planned_chunking_settings() {
        let cli = parse(&["ingest", "--input-dir", "pdfs"]).unwrap();
        let Commands::Ingest {
            input_dir,
            chunk_size,
            chunk_overlap,
            recreate_collection,
            batch_size,
            dry_run,
            ..
        } = cli.command
        else {
            panic!("expected the ingest command");
        };

        assert_eq!(input_dir, PathBuf::from("pdfs"));
        assert_eq!(chunk_size, 1500);
        assert_eq!(chunk_overlap, 200);
        assert_eq!(batch_size, 96);
        assert!(!recreate_collection);
        assert!(!dry_run);
    }

    #[test]
    fn ingest_accepts_the_short_flags() {
        let cli = parse(&[
            "ingest", "-i", "pdfs", "-s", "800", "-o", "100", "-b", "32", "-r", "-d",
        ])
        .unwrap();
        let Commands::Ingest {
            input_dir,
            chunk_size,
            chunk_overlap,
            recreate_collection,
            batch_size,
            dry_run,
            ..
        } = cli.command
        else {
            panic!("expected the ingest command");
        };

        assert_eq!(input_dir, PathBuf::from("pdfs"));
        assert_eq!(chunk_size, 800);
        assert_eq!(chunk_overlap, 100);
        assert_eq!(batch_size, 32);
        assert!(recreate_collection);
        assert!(dry_run);
    }

    #[test]
    fn ingest_rejects_a_chunk_size_that_does_not_fit_in_u16() {
        let err = parse(&["ingest", "-i", "pdfs", "--chunk-size", "70000"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ValueValidation);
    }

    #[test]
    fn query_takes_the_question_as_a_positional_argument() {
        let cli = parse(&["query", "how do I drain the boiler?"]).unwrap();
        let Commands::Query {
            question, top_k, ..
        } = cli.command
        else {
            panic!("expected the query command");
        };

        assert_eq!(question, "how do I drain the boiler?");
        assert_eq!(top_k, 5);
    }

    #[test]
    fn query_requires_a_question() {
        let err = parse(&["query"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn query_top_k_can_be_overridden() {
        let cli = parse(&["query", "a question", "--top-k", "3"]).unwrap();
        let Commands::Query { top_k, .. } = cli.command else {
            panic!("expected the query command");
        };
        assert_eq!(top_k, 3);
    }

    // ---- input that clap refuses ----

    // query::run refuses a top_k of 0 as well, and Qdrant would, but a usage error comes
    // first: it says what is wrong with the command line before anything is connected.
    // 65536 is the first number that does not fit the u16 of the field.
    #[rstest]
    #[case::zero(&["--top-k", "0"])]
    #[case::zero_with_the_short_flag(&["-t", "0"])]
    #[case::too_large_for_a_u16(&["--top-k", "65536"])]
    #[case::not_a_number(&["--top-k", "many"])]
    fn query_rejects_a_top_k_outside_1_to_65535(#[case] top_k_args: &[&str]) {
        let mut args = vec!["query", "a question"];
        args.extend(top_k_args);

        let err = parse(&args).unwrap_err();

        assert_eq!(err.kind(), ErrorKind::ValueValidation);
    }

    // Both ends of the range are allowed. The value parser has to produce the type of the
    // field (u16): one of another type makes reading the field panic.
    #[rstest]
    #[case::smallest("1", 1)]
    #[case::largest("65535", 65535)]
    fn query_accepts_a_top_k_from_1_to_65535(#[case] given: &str, #[case] expected: u16) {
        let cli = parse(&["query", "a question", "--top-k", given]).unwrap();

        let Commands::Query { top_k, .. } = cli.command else {
            panic!("expected the query command");
        };
        assert_eq!(top_k, expected);
    }

    #[rstest]
    #[case::empty("")]
    #[case::spaces("   ")]
    #[case::tabs_and_newlines("\n\t")]
    fn query_rejects_a_blank_question(#[case] question: &str) {
        let err = parse(&["query", question]).unwrap_err();

        assert_eq!(err.kind(), ErrorKind::ValueValidation);
    }

    #[test]
    fn doctor_needs_no_arguments() {
        let cli = parse(&["doctor"]).unwrap();
        assert!(matches!(cli.command, Commands::Doctor { .. }));
    }

    // ---- embedding provider ----

    #[test]
    fn the_provider_defaults_to_azure() {
        // Read the declared default instead of parsing: parsing would also pick
        // up EMBEDDING_PROVIDER from the environment of whoever runs the tests.
        let command = Cli::command();
        let ingest = command.find_subcommand("ingest").unwrap();
        let provider = ingest
            .get_arguments()
            .find(|arg| arg.get_id().as_str() == "provider_kind")
            .expect("the provider flag exists");

        let defaults: Vec<String> = provider
            .get_default_values()
            .iter()
            .map(|value| value.to_string_lossy().into_owned())
            .collect();

        assert_eq!(defaults, vec!["azure"]);
    }

    // The flag beats the environment variable, so these two do not depend on
    // what is set where the tests run.
    #[test]
    fn the_provider_flag_accepts_azure() {
        let cli = parse(&["ingest", "-i", "pdfs", "--provider-kind", "azure"]).unwrap();
        let Commands::Ingest { connection, .. } = cli.command else {
            panic!("expected the ingest command");
        };

        assert!(matches!(connection.provider_kind, ProviderKind::Azure));
    }

    // query has to embed the question with the same provider that ingested the
    // documents, so every command takes the flag.
    #[rstest]
    #[case::ingest(&["ingest", "-i", "pdfs"])]
    #[case::query(&["query", "a question"])]
    #[case::doctor(&["doctor"])]
    fn every_command_accepts_the_provider_flag(#[case] args: &[&str]) {
        let mut args = args.to_vec();
        args.extend(["--provider-kind", "hash"]);

        let cli = parse(&args).unwrap();

        let connection = match cli.command {
            Commands::Ingest { connection, .. }
            | Commands::Query { connection, .. }
            | Commands::Doctor { connection } => connection,
        };
        assert!(matches!(connection.provider_kind, ProviderKind::Hash));
    }

    #[test]
    fn an_unknown_provider_is_rejected_and_the_choices_are_listed() {
        let err = parse(&["ingest", "-i", "pdfs", "--provider-kind", "ollama"]).unwrap_err();

        assert_eq!(err.kind(), ErrorKind::InvalidValue);
        let message = err.to_string();
        assert!(
            message.contains("azure") && message.contains("hash"),
            "the error should list the valid choices, got: {message}"
        );
    }

    // ---- keys ----

    // --help prints the value of an environment variable next to its name, and the .env file is
    // loaded before the arguments are read, so a key that stands there would be printed. The two
    // keys hide their values, in every command that takes them.
    #[rstest]
    #[case::ingest("ingest")]
    #[case::query("query")]
    #[case::doctor("doctor")]
    fn help_never_shows_the_value_of_a_key(#[case] command: &str) {
        let cli = Cli::command();
        let subcommand = cli.find_subcommand(command).unwrap();

        for flag in ["api_key", "qdrant_api_key"] {
            let arg = subcommand
                .get_arguments()
                .find(|arg| arg.get_id().as_str() == flag)
                .expect("the flag exists");

            assert!(
                arg.is_hide_env_values_set(),
                "`{command} --help` would show the value of {flag}"
            );
        }
    }

    // ---- showing and building the provider ----

    // The header of a query names the provider the way the flag spells it, so it can be
    // compared with what was typed when the documents were ingested.
    #[test]
    fn the_provider_is_shown_the_way_the_flag_spells_it() {
        for kind in ProviderKind::value_variants() {
            let flag_value = kind
                .to_possible_value()
                .expect("every provider can be chosen with the flag");

            assert_eq!(kind.to_string(), flag_value.get_name());
        }
    }

    // The provider kind and config of a query for the given kind, made from flags (which
    // beat the environment) the way the commands make theirs.
    fn kind_and_config(provider_kind: &str) -> (ProviderKind, AppConfig) {
        let cli = parse(&[
            "query",
            "a question",
            "--provider-kind",
            provider_kind,
            "--endpoint",
            "https://placeholder.openai.azure.com",
            "--api-key",
            "placeholder",
            "--embedding-deployment",
            "placeholder",
            "--chat-deployment",
            "placeholder",
            "--embedding-dimensions",
            "8",
        ])
        .unwrap();
        let Commands::Query { connection, .. } = cli.command else {
            panic!("expected the query command");
        };
        let kind = connection.provider_kind.clone();
        (kind, AppConfig::try_from(connection).unwrap())
    }

    // Both commands get their provider from build_provider, and the vectors it makes have
    // to be as long as the config says: that is the size the collection is created with.
    #[test]
    fn build_provider_makes_a_hash_provider_with_the_configured_dimensions() {
        let (kind, config) = kind_and_config("hash");

        let provider = build_provider(&kind, &config, DEFAULT_BATCH_SIZE);

        assert!(matches!(provider, Provider::Hash(_)));
        assert_eq!(provider.embedded_dimensions(), 8);
    }

    #[test]
    fn build_provider_makes_an_azure_provider_with_the_configured_dimensions() {
        let (kind, config) = kind_and_config("azure");

        let provider = build_provider(&kind, &config, DEFAULT_BATCH_SIZE);

        assert!(matches!(provider, Provider::Azure(_)));
        assert_eq!(provider.embedded_dimensions(), 8);
    }

    // ---- --retrieval-only ----

    #[test]
    fn query_asks_the_model_unless_retrieval_only_is_given() {
        let cli = parse(&["query", "a question"]).unwrap();

        let Commands::Query { retrieval_only, .. } = cli.command else {
            panic!("expected the query command");
        };
        assert!(!retrieval_only);
    }

    #[test]
    fn query_accepts_retrieval_only() {
        let cli = parse(&["query", "a question", "--retrieval-only"]).unwrap();

        let Commands::Query { retrieval_only, .. } = cli.command else {
            panic!("expected the query command");
        };
        assert!(retrieval_only);
    }

    #[test]
    fn retrieval_only_goes_with_the_other_query_flags() {
        let cli = parse(&[
            "query",
            "--retrieval-only",
            "a question",
            "--top-k",
            "3",
            "--provider-kind",
            "hash",
        ])
        .unwrap();

        let Commands::Query {
            question,
            top_k,
            retrieval_only,
            connection,
        } = cli.command
        else {
            panic!("expected the query command");
        };
        assert_eq!(question, "a question");
        assert_eq!(top_k, 3);
        assert!(retrieval_only);
        assert!(matches!(connection.provider_kind, ProviderKind::Hash));
    }

    // The flag is about the model, and only query has one. ConnectionArgs is shared by all
    // three commands, so a flag declared there would be accepted by ingest and doctor too.
    #[rstest]
    #[case::ingest(&["ingest", "-i", "pdfs"])]
    #[case::doctor(&["doctor"])]
    fn only_query_has_the_retrieval_only_flag(#[case] args: &[&str]) {
        let mut args = args.to_vec();
        args.push("--retrieval-only");

        let err = parse(&args).unwrap_err();

        assert_eq!(err.kind(), ErrorKind::UnknownArgument);
    }

    // --help is where a user learns what the flag does.
    #[test]
    fn the_retrieval_only_flag_is_explained_in_the_help() {
        let command = Cli::command();
        let query = command.find_subcommand("query").unwrap();
        let flag = query
            .get_arguments()
            .find(|arg| arg.get_id().as_str() == "retrieval_only")
            .expect("query has the flag");

        let help = flag.get_help().map(|help| help.to_string());

        assert!(help.is_some_and(|help| !help.trim().is_empty()));
    }

    // ---- what a query prints ----

    // A chat model that gives the one reply it was prepared with and counts how often it
    // was asked. A second question gets NoAnswer.
    struct StubChat {
        reply: Mutex<Option<Result<String, ProviderError>>>,
        asked: Mutex<usize>,
    }

    impl StubChat {
        fn times_asked(&self) -> usize {
            *self.asked.lock().unwrap()
        }
    }

    impl ChatProvider for StubChat {
        async fn complete(
            &self,
            _prompt: &Prompt,
            _schema_name: &str,
            _schema: &Value,
        ) -> Result<String, ProviderError> {
            *self.asked.lock().unwrap() += 1;
            self.reply
                .lock()
                .unwrap()
                .take()
                .unwrap_or(Err(ProviderError::NoAnswer))
        }
    }

    fn replies_with(raw: &str) -> StubChat {
        StubChat {
            reply: Mutex::new(Some(Ok(raw.to_owned()))),
            asked: Mutex::new(0),
        }
    }

    fn fails_with(error: ProviderError) -> StubChat {
        StubChat {
            reply: Mutex::new(Some(Err(error))),
            asked: Mutex::new(0),
        }
    }

    // A model that must not be asked: if it is, its failure ends the test.
    fn not_to_be_asked() -> StubChat {
        fails_with(ProviderError::RequestFailed(
            "the model was asked".to_string(),
        ))
    }

    fn passage(file: &str, page: usize, text: &str) -> RetrievedChunk {
        RetrievedChunk {
            chunk: Chunk {
                source_file: PathBuf::from(file),
                page_number: page,
                chunk_index: 0,
                text: text.to_owned(),
            },
            score: 0.5,
        }
    }

    // The reply of a model that follows the schema: one step, cited to passage 1.
    fn one_step_reply() -> String {
        json!({
            "summary": "Drain the boiler.",
            "unable_to_answer": false,
            "steps": [{
                "instruction": "Open the valve.",
                "warnings": ["WARNING: hot."],
                "source_indices": [1],
            }],
        })
        .to_string()
    }

    // The answer that reply makes when passage 1 is a.pdf page 1.
    fn one_step_answer() -> Answer {
        Answer::Steps {
            summary: "Drain the boiler.".to_string(),
            steps: vec![AnswerStep {
                instruction: "Open the valve.".to_string(),
                warnings: vec!["WARNING: hot.".to_string()],
                sources: vec![1],
            }],
            sources: vec![Source {
                file: PathBuf::from("a.pdf"),
                page: 1,
            }],
        }
    }

    // With a chat model, what is printed is the answer and nothing but the answer.
    #[rstest]
    #[case::azure(ProviderKind::Azure)]
    #[case::local(ProviderKind::Local)]
    #[tokio::test]
    async fn the_answer_is_what_a_query_prints_when_the_model_can_be_asked(
        #[case] provider_kind: ProviderKind,
    ) {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = replies_with(&one_step_reply());

        let output = query_output(
            "how do I drain the boiler?",
            &chunks,
            &provider_kind,
            false,
            &chat,
        )
        .await
        .unwrap();

        assert_eq!(
            output,
            QueryOutput {
                stdout: render_answer(&one_step_answer()),
                stderr: None,
            }
        );
        assert_eq!(chat.times_asked(), 1);
    }

    // --retrieval-only prints the passages the way query did before there was a model, and
    // the model is not asked: that would cost a request nobody wants.
    #[tokio::test]
    async fn retrieval_only_prints_the_passages_without_asking_the_model() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = not_to_be_asked();

        let output = query_output("question", &chunks, &ProviderKind::Azure, true, &chat)
            .await
            .unwrap();

        assert_eq!(
            output,
            QueryOutput {
                stdout: format!("Provider: azure\n{}", render_chunks(&chunks)),
                stderr: None,
            }
        );
        assert_eq!(chat.times_asked(), 0);
    }

    // The hash provider only makes vectors, so there is no model to ask. The passages are
    // printed as with --retrieval-only, and a line on stderr says why there is no answer.
    // It is on stderr so that stdout stays the passages alone.
    #[tokio::test]
    async fn the_hash_provider_prints_the_passages_and_a_note_on_stderr() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = not_to_be_asked();

        let output = query_output("question", &chunks, &ProviderKind::Hash, false, &chat)
            .await
            .unwrap();

        assert_eq!(
            output.stdout,
            format!("Provider: hash\n{}", render_chunks(&chunks))
        );
        let note = output.stderr.expect("a note on stderr");
        assert!(note.contains("hash"), "got: {note:?}");
        assert!(
            !note.trim().is_empty() && !note.trim().contains('\n'),
            "got: {note:?}"
        );
        assert_eq!(chat.times_asked(), 0);
    }

    // Asking for the passages is explanation enough.
    #[tokio::test]
    async fn retrieval_only_with_the_hash_provider_needs_no_note() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = not_to_be_asked();

        let output = query_output("question", &chunks, &ProviderKind::Hash, true, &chat)
            .await
            .unwrap();

        assert_eq!(
            output,
            QueryOutput {
                stdout: format!("Provider: hash\n{}", render_chunks(&chunks)),
                stderr: None,
            }
        );
        assert_eq!(chat.times_asked(), 0);
    }

    // Saying that it cannot answer is an answer: it is printed, and the command succeeds.
    #[tokio::test]
    async fn a_model_that_cannot_answer_is_printed_as_the_output() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let reply = json!({
            "summary": "The passages do not cover the pump.",
            "unable_to_answer": true,
            "steps": [],
        })
        .to_string();

        let output = query_output(
            "question",
            &chunks,
            &ProviderKind::Azure,
            false,
            &replies_with(&reply),
        )
        .await
        .unwrap();

        assert_eq!(
            output,
            QueryOutput {
                stdout: "Unable to answer: The passages do not cover the pump.".to_string(),
                stderr: None,
            }
        );
    }

    // A failed request is the command's error, so nothing is printed on stdout and the exit
    // code and stderr tell what happened.
    #[tokio::test]
    async fn a_failed_request_is_an_error_and_not_an_output() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = fails_with(ProviderError::Refused(
            "I cannot help with that.".to_string(),
        ));

        let err = query_output("question", &chunks, &ProviderKind::Azure, false, &chat)
            .await
            .unwrap_err();

        let chain = format!("{err:#}");
        assert!(chain.contains("I cannot help with that."), "got {chain}");
    }

    // Nothing found is a normal result. With a model it says that it cannot answer, and the
    // model is not asked about nothing.
    #[tokio::test]
    async fn with_no_passages_the_answer_says_it_cannot_answer_and_the_model_is_not_asked() {
        let chat = not_to_be_asked();

        let output = query_output("question", &[], &ProviderKind::Azure, false, &chat)
            .await
            .unwrap();

        assert!(
            output.stdout.starts_with("Unable to answer: "),
            "got: {}",
            output.stdout
        );
        assert_eq!(output.stderr, None);
        assert_eq!(chat.times_asked(), 0);
    }

    #[tokio::test]
    async fn with_no_passages_the_passages_output_is_the_usual_sentence() {
        let chat = not_to_be_asked();

        let output = query_output("question", &[], &ProviderKind::Hash, true, &chat)
            .await
            .unwrap();

        assert_eq!(output.stdout, "Provider: hash\nNo matching passages found.");
    }

    // ---- embedding request settings ----

    #[test]
    fn the_request_settings_default_to_the_providers_own_defaults() {
        // Declared defaults, not a parse: parsing would also read EMBEDDING_* variables
        // from the environment of whoever runs the tests.
        let command = Cli::command();
        let ingest = command.find_subcommand("ingest").unwrap();
        let default_of = |id: &str| -> Vec<String> {
            ingest
                .get_arguments()
                .find(|arg| arg.get_id().as_str() == id)
                .expect("the flag exists")
                .get_default_values()
                .iter()
                .map(|value| value.to_string_lossy().into_owned())
                .collect()
        };

        assert_eq!(
            default_of("request_timeout_secs"),
            vec![DEFAULT_REQUEST_TIMEOUT.as_secs().to_string()]
        );
        assert_eq!(
            default_of("max_attempts"),
            vec![RetryPolicy::default().max_attempts.to_string()]
        );
    }

    // The flags beat the environment variables, so this does not depend on what is set
    // where the tests run. Every command takes them: query embeds with the same provider.
    #[rstest]
    #[case::ingest(&["ingest", "-i", "pdfs"])]
    #[case::query(&["query", "a question"])]
    #[case::doctor(&["doctor"])]
    fn every_command_accepts_the_request_settings(#[case] args: &[&str]) {
        let mut args = args.to_vec();
        args.extend(["--request-timeout-secs", "30", "--max-attempts", "3"]);

        let cli = parse(&args).unwrap();

        let connection = match cli.command {
            Commands::Ingest { connection, .. }
            | Commands::Query { connection, .. }
            | Commands::Doctor { connection } => connection,
        };
        assert_eq!(connection.request_timeout_secs, 30);
        assert_eq!(connection.max_attempts, 3);
    }

    // A timeout of 0 would fail every request at once, and 0 attempts means nothing.
    #[rstest]
    #[case::zero_timeout("--request-timeout-secs", "0")]
    #[case::zero_attempts("--max-attempts", "0")]
    #[case::timeout_not_a_number("--request-timeout-secs", "soon")]
    #[case::attempts_not_a_number("--max-attempts", "many")]
    fn an_unusable_request_setting_is_rejected(#[case] flag: &str, #[case] value: &str) {
        let err = parse(&["ingest", "-i", "pdfs", flag, value]).unwrap_err();

        assert_eq!(err.kind(), ErrorKind::ValueValidation);
    }

    // ---- build_provider ----

    fn app_config(endpoint: &str) -> AppConfig {
        AppConfig {
            azure_openai_endpoint: endpoint.to_string(),
            azure_openai_api_key: "test-key".to_string(),
            azure_openai_api_version: "2024-08-01-preview".to_string(),
            azure_openai_embedding_deployment: "emb-prod".to_string(),
            azure_openai_chat_deployment: "chat-prod".to_string(),
            qdrant_url: Url::parse("http://localhost:6334").unwrap(),
            qdrant_api_key: None,
            qdrant_collection: "machinery_docs".to_string(),
            embedding_dimensions: 8,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            max_attempts: 5,
            local_ai_url: String::new(),
            local_chat_model: String::new(),
            local_embedding_model: String::new(),
        }
    }

    #[test]
    fn build_provider_picks_the_provider_that_was_asked_for() {
        let config = app_config("https://my-resource.openai.azure.com");

        let hash = build_provider(&ProviderKind::Hash, &config, 10);
        let azure = build_provider(&ProviderKind::Azure, &config, 10);

        assert!(matches!(hash, Provider::Hash(_)));
        assert!(matches!(azure, Provider::Azure(_)));
    }

    // The settings have to get from the config into the provider. A server that never
    // answers, a 150 ms timeout and 2 attempts: exactly 2 requests, then "timed out".
    #[tokio::test]
    async fn build_provider_gives_the_azure_provider_the_configured_timeout_and_attempts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(2)))
            .mount(&server)
            .await;
        let config = AppConfig {
            request_timeout: Duration::from_millis(150),
            max_attempts: 2,
            ..app_config(&server.uri())
        };
        let provider = build_provider(&ProviderKind::Azure, &config, 10);

        let err = provider.embed(&["some text"]).await.unwrap_err();

        assert!(err.to_string().contains("timed out"), "got: {err}");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn build_provider_sends_the_configured_key_version_and_embedding_deployment() {
        let server = MockServer::start().await;
        let embedding = vec![0.0_f32; 8];
        Mock::given(method("POST"))
            .and(path("/openai/deployments/emb-prod/embeddings"))
            .and(query_param("api-version", "2024-08-01-preview"))
            .and(header("api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list", "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": 0, "embedding": embedding}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let provider = build_provider(&ProviderKind::Azure, &app_config(&server.uri()), 10);

        let vectors = provider.embed(&["some text"]).await.unwrap();

        assert_eq!(vectors.len(), 1);
    }

    // The settings of a run with the local provider, built the way a command builds them.
    fn local_config(server: &str) -> AppConfig {
        let args = ConnectionArgs {
            endpoint: None,
            api_key: None,
            api_version: "2024-08-01-preview".to_string(),
            embedding_deployment: None,
            chat_deployment: None,
            qdrant_url: "http://localhost:6334".to_string(),
            qdrant_api_key: None,
            qdrant_collection: "machinery_docs".to_string(),
            embedding_dimensions: 8,
            provider_kind: ProviderKind::Local,
            request_timeout_secs: 120,
            max_attempts: 5,
            local_ai_url: Some(format!("{server}/v1")),
            local_embedding_model: Some("embed-local".to_string()),
            local_chat_model: Some("chat-local".to_string()),
        };
        AppConfig::new(args, AzureUse::Nothing).unwrap()
    }

    #[tokio::test]
    async fn build_provider_sends_local_texts_to_the_local_server_and_model() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list", "model": "embed-local",
                "data": [{"object": "embedding", "index": 0, "embedding": vec![0.0_f32; 8]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1}
            })))
            .mount(&server)
            .await;
        let provider = build_provider(&ProviderKind::Local, &local_config(&server.uri()), 10);

        provider.embed(&["some text"]).await.unwrap();

        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let body: Value = requests[0].body_json().unwrap();
        assert_eq!(body["model"], "embed-local");
    }

    // As for Azure: a server that never answers, a 150 ms timeout and 2 attempts.
    #[tokio::test]
    async fn build_provider_gives_the_local_provider_the_configured_timeout_and_attempts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(2)))
            .mount(&server)
            .await;
        let config = AppConfig {
            request_timeout: Duration::from_millis(150),
            max_attempts: 2,
            ..local_config(&server.uri())
        };
        let provider = build_provider(&ProviderKind::Local, &config, 10);

        let err = provider.embed(&["some text"]).await.unwrap_err();

        assert!(err.to_string().contains("timed out"), "got: {err}");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    // ---- build_chat_provider ----

    // A chat completion with every field the client insists on.
    fn chat_completion(content: &str) -> Value {
        json!({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1_700_000_000_u32,
            "model": "gpt-4o-2024-08-06",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })
    }

    async fn ask(provider: &AzureChatProvider) -> Result<String, ProviderError> {
        let prompt = Prompt {
            system: "rules".to_string(),
            user: "question".to_string(),
        };
        provider
            .complete(&prompt, SCHEMA_NAME, &answer_schema())
            .await
    }

    // The key, the version and the chat deployment have to get from the config into the request.
    // The config also names an embedding deployment, and the request must not go there.
    #[tokio::test]
    async fn build_chat_provider_sends_the_configured_key_version_and_chat_deployment() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/openai/deployments/chat-prod/chat/completions"))
            .and(query_param("api-version", "2024-08-01-preview"))
            .and(header("api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion("{}")))
            .expect(1)
            .mount(&server)
            .await;
        let provider = build_chat_provider(&ProviderKind::Azure, &app_config(&server.uri()));

        let reply = ask(&provider).await.unwrap();

        assert_eq!(reply, "{}");
    }

    // The settings have to get from the config into the provider. A server that never answers, a
    // 150 ms timeout and 2 attempts: exactly 2 requests, then "timed out".
    #[tokio::test]
    async fn build_chat_provider_gives_the_provider_the_configured_timeout_and_attempts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(2)))
            .mount(&server)
            .await;
        let config = AppConfig {
            request_timeout: Duration::from_millis(150),
            max_attempts: 2,
            ..app_config(&server.uri())
        };
        let provider = build_chat_provider(&ProviderKind::Azure, &config);

        let err = ask(&provider).await.unwrap_err();

        assert!(err.to_string().contains("timed out"), "got: {err}");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    // ---- the advice of a config error ----

    // A config error says which flag to pass. A flag that does not exist (--api_key for
    // --api-key) sends the user to a second error.
    #[rstest]
    #[case::ingest("ingest")]
    #[case::query("query")]
    #[case::doctor("doctor")]
    fn the_flag_a_missing_setting_error_names_exists(#[case] command: &str) {
        let args = ConnectionArgs {
            endpoint: None,
            api_key: None,
            api_version: "2024-08-01-preview".to_string(),
            embedding_deployment: None,
            chat_deployment: None,
            qdrant_url: "http://localhost:6334".to_string(),
            qdrant_api_key: None,
            qdrant_collection: "docs".to_string(),
            embedding_dimensions: 8,
            provider_kind: ProviderKind::Azure,
            request_timeout_secs: 1,
            max_attempts: 1,
            local_ai_url: None,
            local_chat_model: None,
            local_embedding_model: None,
        };
        let flags: Vec<&str> =
            crate::config::problems(&args, crate::config::AzureUse::EmbeddingsAndChat)
                .iter()
                .filter_map(|problem| match problem {
                    crate::config::ConfigError::Missing { flag, .. } => Some(*flag),
                    _ => None,
                })
                .collect();
        assert_eq!(flags.len(), 4, "every Azure setting is missing: {flags:?}");

        let cli = Cli::command();
        let subcommand = cli.find_subcommand(command).expect("the command exists");
        for flag in flags {
            assert!(
                subcommand
                    .get_arguments()
                    .any(|arg| arg.get_long() == Some(flag)),
                "{command} has no --{flag}"
            );
        }
    }
}
