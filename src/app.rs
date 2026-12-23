//! What the commands do, without the printing. The CLI prints what these functions return, and
//! the web server (next step) will show the same results as HTML, so both work the same way.
//!
//! An `App` is connected once and then answers any number of questions. A web server keeps one
//! in its state and shares it between requests, which is why it has to be `Send + Sync` and why
//! the future of `ask` has to be `Send`. The tests at the end check both at compile time.

use std::path::Path;

use anyhow::{Context, Result};

use crate::{
    ai::{
        azure_chat::AzureChatProvider,
        azure_provider::AzureOpenAiProvider,
        hash_provider::HashProvider,
        local_provider::LocalProvider,
        provider::{ChatProvider, Provider},
        retry::RetryPolicy,
    },
    answer::Answer,
    chunk::{ChunkOptions, RetrievedChunk},
    cli::{ConnectionArgs, ProviderKind},
    config::{AppConfig, AzureUse, problems},
    doctor::{self, Check, Report},
    ingest::{self, IngestSummary},
    query::{answer_from_chunks, run},
    vector_store::qdrant::QdrantStore,
};

/// How many passages go to the embedding provider in one request, unless `ingest --batch-size`
/// says otherwise.
pub const DEFAULT_BATCH_SIZE: u16 = 96;

/// Why the passages are shown instead of an answer when the provider is `hash`.
pub const HASH_NO_CHAT_NOTE: &str =
    "Note: the hash provider has no chat model, so the passages are shown instead of an answer.";

/// The result of a question.
#[derive(Debug, PartialEq)]
pub enum Asked {
    /// The model was asked. This includes `Answer::Unable`: saying that it cannot answer is an
    /// answer too.
    Answer(Answer),
    /// The passages that were found, best first, because the passages were asked for
    /// (`retrieval_only`) or because there is no model to ask. `note` says why there is no
    /// answer when the passages were not asked for.
    Passages {
        chunks: Vec<RetrievedChunk>,
        note: Option<&'static str>,
    },
}

/// Everything a question needs, connected once: the settings, Qdrant, the embedding provider and
/// the chat model.
pub struct App {
    /// The settings as given, for `doctor`, which checks them itself.
    args: ConnectionArgs,
    provider_kind: ProviderKind,
    config: AppConfig,
    store: QdrantStore,
    embedder: Provider,
    chat: AzureChatProvider,
}

impl App {
    /// Reads the settings that `azure` calls for (the first problem is the error, before anything
    /// is contacted), connects to Qdrant and checks that it answers, then builds the providers.
    ///
    /// The chat model is built even when it is never asked (the hash provider, or
    /// `retrieval_only`): building it sends nothing.
    pub async fn connect(args: ConnectionArgs, azure: AzureUse) -> Result<App> {
        let app = App::new(args, azure)?;
        let url = app.config.qdrant_url.as_str();
        app.store
            .health_check()
            .await
            .with_context(|| format!("Cannot reach Qdrant at {url}. Is Docker running?"))?;
        Ok(app)
    }

    /// Like `connect`, but contacts nothing: the Qdrant client only connects when it is first
    /// used. For tests that need an `App` but never ask it anything, such as the web routes
    /// that do not touch Qdrant.
    pub fn new(args: ConnectionArgs, azure: AzureUse) -> Result<App> {
        let provider_kind = args.provider_kind.clone();
        let config = AppConfig::new(args.clone(), azure)?;
        let store =
            QdrantStore::connect(config.qdrant_url.as_str(), config.qdrant_api_key.as_deref())?;
        let embedder = build_provider(&provider_kind, &config, DEFAULT_BATCH_SIZE);
        let chat = build_chat_provider(&provider_kind, &config);
        Ok(App {
            args,
            provider_kind,
            config,
            store,
            embedder,
            chat,
        })
    }

    /// The provider the settings chose, the way the flag spells it.
    pub fn provider_kind(&self) -> &ProviderKind {
        &self.provider_kind
    }

    /// Runs every `doctor` check with the settings this `App` was made with: see `doctor`.
    pub async fn doctor(&self) -> Report {
        doctor(self.args.clone()).await
    }

    /// Ingests the PDFs in `dir` into this App's collection, the way `ingest --input-dir dir`
    /// does with its defaults (chunk size, overlap and batch size), adding to the collection
    /// instead of rebuilding it. The files are stored by their path inside `dir`.
    pub async fn ingest(&self, dir: &Path) -> Result<IngestSummary> {
        ingest::run(
            dir,
            &self.store,
            &self.config.qdrant_collection,
            &self.embedder,
            usize::from(DEFAULT_BATCH_SIZE),
            &ChunkOptions::default(),
            false,
        )
        .await
    }

    /// Finds the `top_k` passages closest to `question` and asks the model for an answer, unless
    /// the passages were asked for or there is no model: see `asked_from_chunks`.
    pub async fn ask(&self, question: &str, top_k: u64, retrieval_only: bool) -> Result<Asked> {
        let collection = &self.config.qdrant_collection;
        let chunks = run(question, &self.store, collection, &self.embedder, top_k).await?;
        asked_from_chunks(
            question,
            chunks,
            &self.provider_kind,
            retrieval_only,
            &self.chat,
        )
        .await
    }
}

/// Decides what a question gets once its passages are found. This is the decision that
/// `cli::query_output` makes today, without the printing:
///
/// - `retrieval_only`: the passages, no note, and the model is not asked;
/// - the hash provider: the passages with `HASH_NO_CHAT_NOTE`, and nothing is asked;
/// - otherwise: the model's answer (`query::answer_from_chunks`). A failed request is the error.
pub async fn asked_from_chunks<C: ChatProvider>(
    question: &str,
    chunks: Vec<RetrievedChunk>,
    provider_kind: &ProviderKind,
    retrieval_only: bool,
    chat: &C,
) -> Result<Asked> {
    match (retrieval_only, provider_kind) {
        (true, _) => Ok(Asked::Passages { chunks, note: None }),
        (false, ProviderKind::Azure | ProviderKind::Local) => Ok(Asked::Answer(
            answer_from_chunks(question, &chunks, chat).await?,
        )),
        (false, ProviderKind::Hash) => Ok(Asked::Passages {
            chunks,
            note: Some(HASH_NO_CHAT_NOTE),
        }),
    }
}

/// The embedding provider the settings chose. Moved here from `cli.rs` as it is.
pub fn build_provider(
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

/// The chat model, with the request timeout and attempts of the settings. Moved here from
/// `cli.rs` as it is.
pub fn build_chat_provider(
    provider_kind: &ProviderKind,
    app_config: &AppConfig,
) -> AzureChatProvider {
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

/// Connects to Qdrant and asks it to answer, so that a stopped container is reported first,
/// before anything is parsed, embedded or searched. Moved here from `cli.rs` as it is.
pub async fn connect_to_qdrant(app_config: &AppConfig) -> Result<QdrantStore> {
    let url = app_config.qdrant_url.as_str();
    let store = QdrantStore::connect(url, app_config.qdrant_api_key.as_deref())?;
    store
        .health_check()
        .await
        .with_context(|| format!("Cannot reach Qdrant at {url}. Is Docker running?"))?;
    Ok(store)
}

/// Runs every `doctor` check and returns the report: the body of `cli::process_doctor` without
/// the printing and the exit code. Moved here from `cli.rs` with `config_for`.
pub async fn doctor(args: ConnectionArgs) -> Report {
    let provider_kind = args.provider_kind.clone();
    let found = problems(&args, AzureUse::for_doctor(&provider_kind));
    let plan = doctor::plan(&found, &provider_kind);
    let mut checks = doctor::check_settings(&found, &provider_kind);

    // The problems are reported above, so the config must not stop at the first one: only the
    // Qdrant URL can stop it now. A missing model setting stays an empty string, and the plan
    // has skipped the checks that would use it.
    let config = AppConfig::new(args, AzureUse::Nothing)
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
    Report { checks }
}

fn config_for(step: doctor::Step, config: Option<&AppConfig>) -> Result<&AppConfig, &'static str> {
    match (step, config) {
        (doctor::Step::Run, Some(config)) => Ok(config),
        (doctor::Step::Skip(reason), _) => Err(reason),
        (doctor::Step::Run, None) => Err(doctor::FIX_THE_URL_FIRST),
    }
}

#[cfg(test)]
mod tests {
    use std::{net::TcpListener, path::PathBuf, sync::Mutex, time::Duration};

    use rstest::rstest;
    use serde_json::{Value, json};
    use url::Url;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{header, method, path, query_param},
    };

    use super::*;
    use crate::{
        ai::{
            azure_provider::DEFAULT_REQUEST_TIMEOUT,
            prompt::Prompt,
            provider::{EmbeddingProvider, ProviderError},
            schema::{SCHEMA_NAME, answer_schema},
        },
        answer::{AnswerStep, Source},
        chunk::Chunk,
        config::ConfigError,
        doctor::{NO_CHAT_MODEL, Status},
    };

    // ---- what a question gets ----

    // A chat model that gives the one reply it was prepared with and counts how often it was
    // asked. A second question gets NoAnswer.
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

    #[rstest]
    #[case::azure(ProviderKind::Azure)]
    #[case::local(ProviderKind::Local)]
    #[tokio::test]
    async fn with_a_chat_model_the_question_gets_its_answer(#[case] provider_kind: ProviderKind) {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.\nWARNING: hot.")];
        let chat = replies_with(&one_step_reply());

        let asked = asked_from_chunks(
            "how do I drain the boiler?",
            chunks,
            &provider_kind,
            false,
            &chat,
        )
        .await
        .unwrap();

        assert_eq!(asked, Asked::Answer(one_step_answer()));
        assert_eq!(chat.times_asked(), 1);
    }

    // Nobody wants to pay for a request when they asked for the passages.
    #[tokio::test]
    async fn retrieval_only_gives_the_passages_without_asking_the_model() {
        let chunks = vec![
            passage("a.pdf", 1, "Open the valve."),
            passage("b.pdf", 7, "Close the valve."),
        ];
        let chat = not_to_be_asked();

        let asked = asked_from_chunks(
            "question",
            chunks.clone(),
            &ProviderKind::Azure,
            true,
            &chat,
        )
        .await
        .unwrap();

        assert_eq!(asked, Asked::Passages { chunks, note: None });
        assert_eq!(chat.times_asked(), 0);
    }

    // The hash provider only makes vectors, so there is no model to ask, and the note says so.
    #[tokio::test]
    async fn the_hash_provider_gives_the_passages_and_says_why() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = not_to_be_asked();

        let asked = asked_from_chunks(
            "question",
            chunks.clone(),
            &ProviderKind::Hash,
            false,
            &chat,
        )
        .await
        .unwrap();

        assert_eq!(
            asked,
            Asked::Passages {
                chunks,
                note: Some(HASH_NO_CHAT_NOTE),
            }
        );
        assert_eq!(chat.times_asked(), 0);
    }

    // The note is printed on one line of stderr, and shown in one line of the web page.
    #[test]
    fn the_hash_note_is_one_line_that_names_the_provider() {
        assert!(HASH_NO_CHAT_NOTE.contains("hash"));
        assert!(!HASH_NO_CHAT_NOTE.trim().is_empty());
        assert!(!HASH_NO_CHAT_NOTE.contains('\n'));
    }

    // Asking for the passages is explanation enough.
    #[tokio::test]
    async fn retrieval_only_with_the_hash_provider_needs_no_note() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = not_to_be_asked();

        let asked = asked_from_chunks("question", chunks.clone(), &ProviderKind::Hash, true, &chat)
            .await
            .unwrap();

        assert_eq!(asked, Asked::Passages { chunks, note: None });
        assert_eq!(chat.times_asked(), 0);
    }

    // Saying that it cannot answer is an answer, not an error.
    #[tokio::test]
    async fn a_model_that_cannot_answer_gives_an_answer_that_says_so() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let reply = json!({
            "summary": "The passages do not cover the pump.",
            "unable_to_answer": true,
            "steps": [],
        })
        .to_string();

        let asked = asked_from_chunks(
            "question",
            chunks,
            &ProviderKind::Azure,
            false,
            &replies_with(&reply),
        )
        .await
        .unwrap();

        assert_eq!(
            asked,
            Asked::Answer(Answer::Unable {
                reason: "The passages do not cover the pump.".to_string(),
            })
        );
    }

    #[tokio::test]
    async fn a_failed_request_is_the_error() {
        let chunks = vec![passage("a.pdf", 1, "Open the valve.")];
        let chat = fails_with(ProviderError::Refused(
            "I cannot help with that.".to_string(),
        ));

        let err = asked_from_chunks("question", chunks, &ProviderKind::Azure, false, &chat)
            .await
            .unwrap_err();

        let chain = format!("{err:#}");
        assert!(chain.contains("I cannot help with that."), "got {chain}");
        assert_eq!(chat.times_asked(), 1);
    }

    // Nothing found is a normal result: the answer says that it cannot answer, and the model is
    // not asked about nothing.
    #[tokio::test]
    async fn with_no_passages_the_answer_says_it_cannot_answer_and_the_model_is_not_asked() {
        let chat = not_to_be_asked();

        let asked = asked_from_chunks("question", vec![], &ProviderKind::Azure, false, &chat)
            .await
            .unwrap();

        assert!(
            matches!(asked, Asked::Answer(Answer::Unable { .. })),
            "got {asked:?}"
        );
        assert_eq!(chat.times_asked(), 0);
    }

    #[tokio::test]
    async fn with_no_passages_the_passages_are_an_empty_list() {
        let chat = not_to_be_asked();

        let asked = asked_from_chunks("question", vec![], &ProviderKind::Hash, true, &chat)
            .await
            .unwrap();

        assert_eq!(
            asked,
            Asked::Passages {
                chunks: vec![],
                note: None,
            }
        );
    }

    // ---- build_provider and build_chat_provider (moved from cli.rs) ----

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
            local_embedding_model: String::new(),
            local_chat_model: String::new(),
        }
    }

    // The vectors have to be as long as the config says: that is the size the collection is
    // created with.
    #[test]
    fn build_provider_picks_the_provider_that_was_asked_for_with_the_configured_dimensions() {
        let config = app_config("https://my-resource.openai.azure.com");

        let hash = build_provider(&ProviderKind::Hash, &config, 10);
        let azure = build_provider(&ProviderKind::Azure, &config, 10);

        assert!(matches!(hash, Provider::Hash(_)));
        assert!(matches!(azure, Provider::Azure(_)));
        assert_eq!(hash.embedded_dimensions(), 8);
        assert_eq!(azure.embedded_dimensions(), 8);
    }

    // A server that never answers, a 150 ms timeout and 2 attempts: exactly 2 requests, then
    // "timed out".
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

    async fn ask_chat(provider: &AzureChatProvider) -> Result<String, ProviderError> {
        let prompt = Prompt {
            system: "rules",
            user: "question".to_string(),
        };
        provider
            .complete(&prompt, SCHEMA_NAME, &answer_schema())
            .await
    }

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

        let reply = ask_chat(&provider).await.unwrap();

        assert_eq!(reply, "{}");
    }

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

        let err = ask_chat(&provider).await.unwrap_err();

        assert!(err.to_string().contains("timed out"), "got: {err}");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    // ---- connecting (no Docker: Qdrant is a port nobody listens on) ----

    // A local address where nothing listens: connecting to it is refused at once.
    fn no_qdrant() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        format!("http://127.0.0.1:{port}")
    }

    // Settings made by hand, so that neither .env nor the environment of whoever runs the tests
    // changes them. Every Azure setting is there except the chat deployment.
    fn args(provider_kind: ProviderKind, qdrant_url: &str) -> ConnectionArgs {
        ConnectionArgs {
            endpoint: Some("https://my-resource.openai.azure.com".to_string()),
            api_key: Some("test-key".to_string()),
            api_version: "2024-08-01-preview".to_string(),
            embedding_deployment: Some("emb-prod".to_string()),
            chat_deployment: None,
            qdrant_url: qdrant_url.to_string(),
            qdrant_api_key: None,
            qdrant_collection: "machinery_docs".to_string(),
            embedding_dimensions: 8,
            provider_kind,
            request_timeout_secs: 120,
            max_attempts: 5,
            local_ai_url: None,
            local_embedding_model: None,
            local_chat_model: None,
        }
    }

    // A wrong setting is reported before anything is contacted: Qdrant is down here as well, and
    // the error is still about the setting.
    #[tokio::test]
    async fn a_missing_setting_is_the_error_before_qdrant_is_contacted() {
        let mut args = args(ProviderKind::Azure, &no_qdrant());
        args.endpoint = None;

        let err = App::connect(args, AzureUse::Embeddings)
            .await
            .err()
            .expect("no endpoint");

        assert!(
            matches!(
                err.downcast_ref::<ConfigError>(),
                Some(ConfigError::Missing {
                    env_var: "AZURE_OPENAI_ENDPOINT",
                    ..
                })
            ),
            "got: {err:#}"
        );
    }

    // `connect` asks for the settings its caller says it uses, no more: the passages need no chat
    // deployment, an answer does. Getting past the settings shows as the Qdrant error.
    #[rstest]
    #[case::passages_need_no_chat_deployment(AzureUse::Embeddings, "Cannot reach Qdrant")]
    #[case::answers_do(AzureUse::EmbeddingsAndChat, "AZURE_OPENAI_CHAT_DEPLOYMENT")]
    #[tokio::test]
    async fn connect_asks_only_for_the_settings_it_is_told_to(
        #[case] azure: AzureUse,
        #[case] expected: &str,
    ) {
        let err = App::connect(args(ProviderKind::Azure, &no_qdrant()), azure)
            .await
            .err()
            .expect("Qdrant is down");

        let chain = format!("{err:#}");
        assert!(chain.contains(expected), "got: {chain}");
    }

    // The same message as the commands give today, with the address that was tried.
    #[tokio::test]
    async fn a_stopped_qdrant_is_named_with_its_address() {
        let qdrant = no_qdrant();

        let err = App::connect(args(ProviderKind::Hash, &qdrant), AzureUse::Nothing)
            .await
            .err()
            .expect("Qdrant is down");

        let chain = format!("{err:#}");
        assert!(
            chain.starts_with(&format!("Cannot reach Qdrant at {qdrant}")),
            "got: {chain}"
        );
        assert!(chain.contains("Is Docker running?"), "got: {chain}");
    }

    // `new` contacts nothing, so it works with Qdrant down, but it still checks the settings.
    #[test]
    fn new_contacts_nothing_but_checks_the_settings() {
        let app = App::new(args(ProviderKind::Hash, &no_qdrant()), AzureUse::Nothing)
            .expect("nothing is contacted");
        assert!(matches!(app.provider_kind(), ProviderKind::Hash));

        let err = App::new(
            args(ProviderKind::Azure, &no_qdrant()),
            AzureUse::EmbeddingsAndChat,
        )
        .err()
        .expect("no chat deployment");
        assert!(
            format!("{err:#}").contains("AZURE_OPENAI_CHAT_DEPLOYMENT"),
            "got: {err:#}"
        );
    }

    // ---- doctor (moved from cli.rs) ----

    // The App runs doctor with its own settings: the Qdrant it was made with is the one checked.
    #[tokio::test]
    async fn an_app_runs_doctor_with_its_own_settings() {
        let qdrant = no_qdrant();
        let app = App::new(args(ProviderKind::Hash, &qdrant), AzureUse::Nothing).unwrap();

        let report = app.doctor().await;

        assert_eq!(report, doctor(args(ProviderKind::Hash, &qdrant)).await);
        let qdrant_check = &report.checks[1];
        assert_eq!(qdrant_check.status, Status::Fail);
        assert!(
            qdrant_check.message.contains(&qdrant),
            "got: {qdrant_check:?}"
        );
    }

    // Every check is in the report, in order, also when one of them fails. The hash provider
    // makes no request and has no chat model, so those two are skipped.
    #[tokio::test]
    async fn doctor_reports_every_check_in_order() {
        let report = doctor(args(ProviderKind::Hash, &no_qdrant())).await;

        let names: Vec<&str> = report.checks.iter().map(|check| check.name).collect();
        assert_eq!(names, ["Settings", "Qdrant", "Embeddings", "Chat"]);
        let status_of = |name: &str| {
            let check = report
                .checks
                .iter()
                .find(|check| check.name == name)
                .unwrap();
            (check.status, check.message.clone())
        };
        assert_eq!(status_of("Settings").0, Status::Ok);
        assert_eq!(status_of("Qdrant").0, Status::Fail);
        assert_eq!(status_of("Embeddings").0, Status::Skipped);
        assert_eq!(
            status_of("Chat"),
            (Status::Skipped, NO_CHAT_MODEL.to_string())
        );
    }

    // doctor asks Azure once and does not wait long, whatever the settings say (5 attempts here):
    // one request for the embeddings and one for the chat check, each cut off after the 1 s
    // timeout of the settings.
    #[tokio::test]
    async fn doctor_asks_azure_once_per_check() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(5)))
            .mount(&server)
            .await;
        let mut args = args(ProviderKind::Azure, &no_qdrant());
        args.endpoint = Some(server.uri());
        args.chat_deployment = Some("chat-prod".to_string());
        args.request_timeout_secs = 1;

        let report = doctor(args).await;

        assert_eq!(server.received_requests().await.unwrap().len(), 2);
        let status_of = |name: &str| {
            report
                .checks
                .iter()
                .find(|check| check.name == name)
                .unwrap()
                .status
        };
        assert_eq!(status_of("Embeddings"), Status::Fail);
        assert_eq!(status_of("Chat"), Status::Fail);
    }

    // ---- what a web server needs (checked when this compiles) ----

    // A web server keeps one App and shares it between requests on many threads.
    #[test]
    fn an_app_can_be_shared_between_threads() {
        fn shared<T: Send + Sync + 'static>() {}
        shared::<App>();
    }

    // Each request is a task that the runtime may move to another thread at any `.await`, so the
    // futures have to be Send. This only has to compile: it is never called.
    #[allow(dead_code)]
    fn the_futures_a_web_server_awaits_can_move_between_threads(app: &App) {
        fn sendable<T: Send>(_: &T) {}
        sendable(&app.ask("question", 5, false));
        sendable(&app.doctor());
        sendable(&app.ingest(std::path::Path::new("pdfs")));
        sendable(&doctor(args(ProviderKind::Hash, "http://localhost:6334")));
        sendable(&App::connect(
            args(ProviderKind::Hash, "http://localhost:6334"),
            AzureUse::Nothing,
        ));
    }
}
