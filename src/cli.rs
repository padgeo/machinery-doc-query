use crate::{
    ai::{azure_provider::DEFAULT_REQUEST_TIMEOUT, provider::Provider, retry::RetryPolicy},
    app::{self, App, Asked, DEFAULT_BATCH_SIZE, build_provider, connect_to_qdrant},
    chunk::ChunkOptions,
    config::{AppConfig, AzureUse},
    ingest,
    render::{render_answer, render_chunks},
    web::{self, AppState},
};
use anyhow::{Context, Error, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum, value_parser};
use std::{fmt::Display, io::Write, net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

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
    /// Start the web interface: a page in the browser to ask questions. It uses the same
    /// settings as `query`. Stop it with Ctrl-C.
    Serve {
        /// Address and port to listen on. The default keeps it on this machine; another
        /// address lets other machines in, and there is no login.
        #[arg(long, default_value = "127.0.0.1:3000")]
        bind: SocketAddr,
        /// The folder that was ingested. Its PDFs are then served, and each source becomes a
        /// link that opens the PDF at the cited page. Only PDF files are served.
        #[arg(long)]
        docs_dir: Option<PathBuf>,
        /// Seconds a question may take before the page stops it and says so. Without a limit a
        /// slow model would leave the page waiting for minutes, through every retry.
        #[arg(
            long,
            default_value_t = web::DEFAULT_ASK_TIMEOUT.as_secs(),
            value_parser = value_parser!(u64).range(1..)
        )]
        web_timeout_secs: u64,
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

#[derive(Args, Clone, Debug)]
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
        Commands::Serve {
            bind,
            docs_dir,
            web_timeout_secs,
            connection,
        } => {
            let ask_timeout = Duration::from_secs(web_timeout_secs);
            process_serve(bind, docs_dir, ask_timeout, connection).await
        }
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

async fn process_query(
    question: String,
    top_k: u16,
    connection: ConnectionArgs,
    retrieval_only: bool,
) -> Result<()> {
    let provider_kind = connection.provider_kind.clone();
    let azure = AzureUse::for_query(&provider_kind, retrieval_only);
    let app = App::connect(connection, azure).await?;
    let asked = app.ask(&question, u64::from(top_k), retrieval_only).await?;
    let output = render_asked(&asked, &provider_kind);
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

/// What a query prints for an `Asked`: the answer, or a header naming the provider and the
/// passages, the way the query command prints them today. A note goes to stderr, so that stdout
/// is the answer, or the passages, alone.
fn render_asked(asked: &Asked, provider_kind: &ProviderKind) -> QueryOutput {
    match asked {
        Asked::Answer(answer) => QueryOutput {
            stdout: render_answer(answer),
            stderr: None,
        },
        Asked::Passages { chunks, note } => QueryOutput {
            stdout: format!("Provider: {provider_kind}\n{}", render_chunks(chunks)),
            stderr: note.map(str::to_owned),
        },
    }
}

async fn process_doctor(connection: ConnectionArgs) -> Result<()> {
    let report = app::doctor(connection).await;
    println!("{}", report.render());
    if report.failed() > 0 {
        bail!("{}", report.summary());
    }
    Ok(())
}

/// Connects first, so a wrong setting or a stopped Qdrant fails the way `query` does, before
/// anything listens. Then it prints the address it really got (with `--bind 127.0.0.1:0` the
/// system picks the port) and answers until Ctrl-C.
///
/// A docs folder that cannot be opened is reported first, because it is a typo on the command
/// line.
async fn process_serve(
    bind: SocketAddr,
    docs_dir: Option<PathBuf>,
    ask_timeout: Duration,
    connection: ConnectionArgs,
) -> Result<()> {
    let docs_dir = docs_dir.as_deref().map(web::open_docs_dir).transpose()?;
    let azure = AzureUse::for_query(&connection.provider_kind, false);
    let app = App::connect(connection, azure).await?;
    // These lines are for whoever watches. A server must not stop because nobody reads them
    // (a closed stdout, `serve | head -1`), and println! would panic on the broken pipe, so
    // their errors are ignored.
    if let Some(warning) = web::bind_warning(&bind) {
        let _ = writeln!(std::io::stderr(), "{warning}");
    }
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .with_context(|| format!("Cannot listen on {bind}"))?;
    let addr = listener.local_addr()?;
    let mut out = std::io::stdout();
    let _ = writeln!(out, "Listening on http://{addr}");
    if let Some(dir) = &docs_dir {
        let _ = writeln!(out, "Serving the PDFs in {}", dir.display());
    }
    let state = AppState::new(app, docs_dir, ask_timeout);
    web::serve(listener, Arc::new(state), ctrl_c())
        .await
        .context("The web server stopped")?;
    Ok(())
}

// Completes on Ctrl-C. If the handler cannot be installed, the server runs until it is killed.
async fn ctrl_c() {
    if tokio::signal::ctrl_c().await.is_err() {
        std::future::pending::<()>().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        answer::{Answer, AnswerStep, Source},
        chunk::{Chunk, RetrievedChunk},
    };
    use clap::{CommandFactory, error::ErrorKind};
    use rstest::rstest;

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

    // ---- serve ----

    #[test]
    fn serve_listens_on_this_machine_only_by_default() {
        let cli = parse(&["serve"]).unwrap();
        let Commands::Serve { bind, .. } = cli.command else {
            panic!("expected serve, got {:?}", cli.command);
        };
        assert_eq!(bind, "127.0.0.1:3000".parse::<SocketAddr>().unwrap());
    }

    #[rstest]
    #[case::any_port("127.0.0.1:0", "127.0.0.1:0")]
    #[case::the_lan("0.0.0.0:8080", "0.0.0.0:8080")]
    #[case::ipv6("[::1]:3000", "[::1]:3000")]
    fn serve_takes_an_address_and_port(#[case] given: &str, #[case] expected: &str) {
        let cli = parse(&["serve", "--bind", given]).unwrap();
        let Commands::Serve { bind, .. } = cli.command else {
            panic!("expected serve, got {:?}", cli.command);
        };
        assert_eq!(bind, expected.parse::<SocketAddr>().unwrap());
    }

    #[test]
    fn serve_has_no_docs_folder_unless_one_is_given() {
        let Commands::Serve { docs_dir, .. } = parse(&["serve"]).unwrap().command else {
            panic!("expected serve");
        };
        assert_eq!(docs_dir, None);

        let cli = parse(&["serve", "--docs-dir", "manuals"]).unwrap();
        let Commands::Serve { docs_dir, .. } = cli.command else {
            panic!("expected serve");
        };
        assert_eq!(docs_dir, Some(PathBuf::from("manuals")));
    }

    #[test]
    fn serve_stops_a_question_after_90_seconds_unless_told_otherwise() {
        let Commands::Serve {
            web_timeout_secs, ..
        } = parse(&["serve"]).unwrap().command
        else {
            panic!("expected serve");
        };
        assert_eq!(web_timeout_secs, 90);

        let cli = parse(&["serve", "--web-timeout-secs", "300"]).unwrap();
        let Commands::Serve {
            web_timeout_secs, ..
        } = cli.command
        else {
            panic!("expected serve");
        };
        assert_eq!(web_timeout_secs, 300);
    }

    // 0 would stop every question at once.
    #[rstest]
    #[case::zero("0")]
    #[case::negative("-5")]
    #[case::not_a_number("soon")]
    fn serve_refuses_a_time_limit_below_one_second(#[case] given: &str) {
        let err = parse(&["serve", "--web-timeout-secs", given]).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                ErrorKind::ValueValidation | ErrorKind::UnknownArgument
            ),
            "got: {err}"
        );
    }

    // A host name or a missing port is a usage error, before anything is connected.
    #[rstest]
    #[case::no_port("127.0.0.1")]
    #[case::a_host_name("localhost:3000")]
    #[case::port_too_large("127.0.0.1:70000")]
    fn serve_rejects_a_bind_that_is_not_an_address_and_port(#[case] given: &str) {
        let err = parse(&["serve", "--bind", given]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ValueValidation);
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
    #[case::serve(&["serve"])]
    fn every_command_accepts_the_provider_flag(#[case] args: &[&str]) {
        let mut args = args.to_vec();
        args.extend(["--provider-kind", "hash"]);

        let cli = parse(&args).unwrap();

        let connection = match cli.command {
            Commands::Ingest { connection, .. }
            | Commands::Query { connection, .. }
            | Commands::Doctor { connection }
            | Commands::Serve { connection, .. } => connection,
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
    #[case::serve(&["serve"])]
    fn every_command_accepts_the_request_settings(#[case] args: &[&str]) {
        let mut args = args.to_vec();
        args.extend(["--request-timeout-secs", "30", "--max-attempts", "3"]);

        let cli = parse(&args).unwrap();

        let connection = match cli.command {
            Commands::Ingest { connection, .. }
            | Commands::Query { connection, .. }
            | Commands::Doctor { connection }
            | Commands::Serve { connection, .. } => connection,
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
            local_embedding_model: None,
            local_chat_model: None,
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

    // ---- render_asked ----

    #[test]
    fn an_answer_is_printed_as_render_answer_prints_it() {
        let output = render_asked(&Asked::Answer(one_step_answer()), &ProviderKind::Azure);

        assert_eq!(
            output,
            QueryOutput {
                stdout: render_answer(&one_step_answer()),
                stderr: None,
            }
        );
    }

    #[test]
    fn an_answer_that_cannot_answer_is_one_line() {
        let asked = Asked::Answer(Answer::Unable {
            reason: "The passages do not cover the pump.".to_string(),
        });

        let output = render_asked(&asked, &ProviderKind::Azure);

        assert_eq!(
            output,
            QueryOutput {
                stdout: "Unable to answer: The passages do not cover the pump.".to_string(),
                stderr: None,
            }
        );
    }

    // The header names the provider that found the passages.
    #[rstest]
    #[case::azure(ProviderKind::Azure, "Provider: azure\n")]
    #[case::hash(ProviderKind::Hash, "Provider: hash\n")]
    fn the_passages_are_printed_under_a_header_that_names_the_provider(
        #[case] provider_kind: ProviderKind,
        #[case] header: &str,
    ) {
        let chunks = vec![
            passage("a.pdf", 1, "Open the valve."),
            passage("b.pdf", 7, "Close the valve."),
        ];
        let asked = Asked::Passages {
            chunks: chunks.clone(),
            note: None,
        };

        let output = render_asked(&asked, &provider_kind);

        assert_eq!(
            output,
            QueryOutput {
                stdout: format!("{header}{}", render_chunks(&chunks)),
                stderr: None,
            }
        );
    }

    // The note goes to stderr as it is, so stdout stays the passages alone.
    #[test]
    fn the_note_goes_to_stderr() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let asked = Asked::Passages {
            chunks: chunks.clone(),
            note: Some("Note: a note."),
        };

        let output = render_asked(&asked, &ProviderKind::Hash);

        assert_eq!(
            output,
            QueryOutput {
                stdout: format!("Provider: hash\n{}", render_chunks(&chunks)),
                stderr: Some("Note: a note.".to_string()),
            }
        );
    }

    #[test]
    fn no_passages_print_the_usual_sentence() {
        let asked = Asked::Passages {
            chunks: vec![],
            note: None,
        };

        let output = render_asked(&asked, &ProviderKind::Hash);

        assert_eq!(output.stdout, "Provider: hash\nNo matching passages found.");
    }
}
