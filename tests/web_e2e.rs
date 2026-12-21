// The web routes against a real Qdrant in Docker (the shared throwaway container of
// tests/common), with the hash provider or with a mock playing Azure. The requests go straight
// to the router, the way a browser would send them, with no socket. Every test uses a
// collection of its own. Docker has to be running, and two `cargo test` runs must not overlap.

mod common;

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use common::{
    azure::{API_KEY, API_VERSION, HASH_SIZE, azure, azure_rejects, model_says},
    qdrant_url,
};
use http_body_util::BodyExt;
use machinery_doc_query::{
    ai::{hash_provider::HashProvider, provider::EmbeddingProvider},
    app::{App, HASH_NO_CHAT_NOTE},
    chunk::Chunk,
    cli::{ConnectionArgs, ProviderKind},
    config::AzureUse,
    vector_store::qdrant::QdrantStore,
    web::{AppState, DEFAULT_ASK_TIMEOUT, open_docs_dir, router},
};
use serde_json::json;
use tower::ServiceExt;
use wiremock::MockServer;

const TEXTS: [&str; 3] = [
    "Open the drain valve slowly.",
    "Disconnect the mains before you open the cover.",
    "<script>alert('pwned')</script> Fill the tank with clean water.",
];

// Stores TEXTS in `collection` the way ingest does, pages 1 to 3 of manual.pdf, with the vectors
// of the hash provider: the ones the mock Azure makes too.
async fn stored(collection: &str) {
    let store = QdrantStore::connect(qdrant_url(), None).unwrap();
    let provider = HashProvider {
        dimensions: HASH_SIZE,
    };
    let chunks: Vec<Chunk> = TEXTS
        .iter()
        .enumerate()
        .map(|(index, text)| Chunk {
            source_file: PathBuf::from("manual.pdf"),
            page_number: index + 1,
            chunk_index: index,
            text: text.to_string(),
        })
        .collect();
    let vectors = provider.embed(&TEXTS).await.unwrap();
    store
        .ensure_collection(collection, u64::from(HASH_SIZE), true)
        .await
        .unwrap();
    store
        .upsert_chunks(collection, &chunks, &vectors)
        .await
        .unwrap();
}

// Settings made by hand, so that neither .env nor the environment of whoever runs the tests
// changes them.
fn args(
    collection: &str,
    provider_kind: ProviderKind,
    azure: Option<&MockServer>,
) -> ConnectionArgs {
    ConnectionArgs {
        endpoint: azure.map(MockServer::uri),
        api_key: Some(API_KEY.to_string()),
        api_version: API_VERSION.to_string(),
        embedding_deployment: Some("emb-e2e".to_string()),
        chat_deployment: Some("chat-e2e".to_string()),
        qdrant_url: qdrant_url().to_string(),
        qdrant_api_key: None,
        qdrant_collection: collection.to_string(),
        embedding_dimensions: HASH_SIZE,
        provider_kind,
        request_timeout_secs: 10,
        max_attempts: 1,
    }
}

async fn hash_state(collection: &str) -> Arc<AppState> {
    let app = App::connect(
        args(collection, ProviderKind::Hash, None),
        AzureUse::Nothing,
    )
    .await
    .unwrap();
    Arc::new(AppState {
        app,
        docs_dir: None,
        ask_timeout: DEFAULT_ASK_TIMEOUT,
    })
}

// The hash provider with the PDFs served from `docs_dir`.
async fn hash_state_with_docs(collection: &str, docs_dir: &std::path::Path) -> Arc<AppState> {
    let app = App::connect(
        args(collection, ProviderKind::Hash, None),
        AzureUse::Nothing,
    )
    .await
    .unwrap();
    Arc::new(AppState {
        app,
        docs_dir: Some(open_docs_dir(docs_dir).unwrap()),
        ask_timeout: DEFAULT_ASK_TIMEOUT,
    })
}

async fn azure_state(collection: &str, azure: &MockServer) -> Arc<AppState> {
    let args = args(collection, ProviderKind::Azure, Some(azure));
    let app = App::connect(args, AzureUse::EmbeddingsAndChat)
        .await
        .unwrap();
    Arc::new(AppState {
        app,
        docs_dir: None,
        ask_timeout: DEFAULT_ASK_TIMEOUT,
    })
}

// The status button, pressed with htmx: the status and the report.
async fn run_checks(state: Arc<AppState>) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri("/status/check")
        .header("HX-Request", "true")
        .body(Body::empty())
        .unwrap();
    let response = router(state).oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

// The badge in the row of one check.
fn badge_of<'a>(html: &'a str, name: &str) -> &'a str {
    let row = &html[html.find(&format!("<th>{name}</th>")).expect(name)..];
    let start = row.find(r#"class="badge "#).expect("a badge") + r#"class="badge "#.len();
    let end = start + row[start..].find('"').unwrap();
    &row[start..end]
}

// The ask form, sent by htmx: the status and the fragment.
async fn ask(state: Arc<AppState>, fields: &[(&str, &str)]) -> (StatusCode, String) {
    let body = url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(fields)
        .finish();
    let request = Request::builder()
        .method("POST")
        .uri("/ask")
        .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
        .header("HX-Request", "true")
        .body(Body::from(body))
        .unwrap();
    let response = router(state).oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

// ---- the hash provider: passages ----

// The same text gets the same vector, so the passage whose text is asked comes first, with a
// score of 1.
#[tokio::test]
async fn the_hash_provider_shows_the_note_and_the_passages_best_first() {
    stored("web_hash_best_first").await;
    let state = hash_state("web_hash_best_first").await;

    let (status, html) = ask(state, &[("question", TEXTS[1])]).await;

    assert_eq!(status, StatusCode::OK);
    let note = html.find(HASH_NO_CHAT_NOTE).expect("the note");
    let best = html
        .find("manual.pdf, page 2, score 1.00")
        .expect("the passage asked for, first");
    assert!(note < best, "got: {html}");
    assert_eq!(html.matches(r#"class="heading""#).count(), 3, "got: {html}");
}

#[tokio::test]
async fn passages_only_and_top_k_are_taken_from_the_form() {
    stored("web_hash_top_k").await;
    let state = hash_state("web_hash_top_k").await;

    let fields = [
        ("question", TEXTS[0]),
        ("retrieval_only", "true"),
        ("top_k", "2"),
    ];
    let (status, html) = ask(state, &fields).await;

    assert_eq!(status, StatusCode::OK);
    assert!(!html.contains(HASH_NO_CHAT_NOTE), "got: {html}");
    assert_eq!(html.matches(r#"class="heading""#).count(), 2, "got: {html}");
    assert!(
        html.contains("manual.pdf, page 1, score 1.00"),
        "got: {html}"
    );
}

// A PDF can hold anything. A tag in its text is shown as text, never run.
#[tokio::test]
async fn a_tag_in_a_passage_is_shown_as_text() {
    stored("web_hash_script").await;
    let state = hash_state("web_hash_script").await;

    let (status, html) = ask(state, &[("question", TEXTS[2])]).await;

    assert_eq!(status, StatusCode::OK);
    assert!(!html.contains("<script"), "not escaped: {html}");
    assert!(html.contains("&#60;script&#62;"), "got: {html}");
    assert!(
        html.contains("Fill the tank with clean water."),
        "got: {html}"
    );
}

#[tokio::test]
async fn a_collection_that_was_never_ingested_says_to_run_ingest() {
    let state = hash_state("web_never_ingested").await;

    let (status, html) = ask(state, &[("question", "anything")]).await;

    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(html.contains(r#"class="error""#), "got: {html}");
    assert!(
        html.contains("does not exist. Run ingest first."),
        "got: {html}"
    );
}

// With the PDFs served, each passage links to its page, to open in a new tab.
#[tokio::test]
async fn with_a_docs_folder_each_passage_links_to_its_page() {
    stored("web_hash_links").await;
    let docs = tempfile::TempDir::new().unwrap();
    let state = hash_state_with_docs("web_hash_links", docs.path()).await;

    let (status, html) = ask(state, &[("question", TEXTS[1])]).await;

    assert_eq!(status, StatusCode::OK);
    for page in 1..=3 {
        let link = format!(r#"<a href="/docs/manual.pdf#page={page}" target="_blank""#);
        assert!(html.contains(&link), "no link to page {page}: {html}");
    }
}

// ---- Azure: an answer ----

// The PRD's success criterion, in the browser: the step, its warning under it and the page it
// comes from.
#[tokio::test]
async fn an_answer_shows_each_warning_under_its_step_and_the_sources() {
    stored("web_azure_steps").await;
    let answer = json!({
        "summary": "Make the boiler safe, then drain it.",
        "unable_to_answer": false,
        "steps": [
            {
                "instruction": "Disconnect the mains.",
                "warnings": ["DANGER: live parts behind the cover."],
                "source_indices": [1],
            },
            {
                "instruction": "Open the drain valve slowly.",
                "warnings": [],
                "source_indices": [2],
            },
        ],
    });
    let azure = azure(model_says(&answer), 1).await;
    let state = azure_state("web_azure_steps", &azure).await;

    let (status, html) = ask(state, &[("question", TEXTS[1])]).await;

    assert_eq!(status, StatusCode::OK);
    let summary = html.find("Make the boiler safe").expect("the summary");
    let step = html.find("Disconnect the mains.").expect("step 1");
    let warning = html.find("DANGER: live parts").expect("its warning");
    let next = html.find("Open the drain valve slowly.").expect("step 2");
    let sources = html.find("Sources").expect("the sources");
    assert!(
        summary < step && step < warning && warning < next && next < sources,
        "out of order: {html}"
    );
    // Passage 1 is the question's own text (page 2); passage 2 is the next best.
    assert!(html.contains("[1] manual.pdf, page 2"), "got: {html}");
}

#[tokio::test]
async fn a_model_that_cannot_answer_shows_the_reason() {
    stored("web_azure_unable").await;
    let answer = json!({
        "summary": "The passages do not cover the pump.",
        "unable_to_answer": true,
        "steps": [],
    });
    let azure = azure(model_says(&answer), 1).await;
    let state = azure_state("web_azure_unable", &azure).await;

    let (status, html) = ask(state, &[("question", "How do I prime the pump?")]).await;

    assert_eq!(status, StatusCode::OK);
    assert!(
        html.contains("Unable to answer: The passages do not cover the pump."),
        "got: {html}"
    );
}

// What Azure said is kept, so the page says what to fix.
#[tokio::test]
async fn a_rejected_key_shows_what_azure_said() {
    stored("web_azure_401").await;
    let rejected = azure_rejects(
        401,
        "401",
        "Access denied due to invalid subscription key or wrong API endpoint.",
    );
    let azure = azure(rejected, 1).await;
    let state = azure_state("web_azure_401", &azure).await;

    let (status, html) = ask(state, &[("question", TEXTS[0])]).await;

    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(html.contains(r#"class="error""#), "got: {html}");
    assert!(html.contains("Access denied"), "got: {html}");
    assert!(html.contains("401"), "got: {html}");
}

// Passages only with Azure: the question is embedded, and the model is never asked.
#[tokio::test]
async fn passages_only_never_asks_the_model() {
    stored("web_azure_passages").await;
    let azure = azure(model_says(&json!({})), 0).await;
    let state = azure_state("web_azure_passages", &azure).await;

    let fields = [("question", TEXTS[0]), ("retrieval_only", "true")];
    let (status, html) = ask(state, &fields).await;

    assert_eq!(status, StatusCode::OK);
    assert!(
        html.contains("manual.pdf, page 1, score 1.00"),
        "got: {html}"
    );
    assert!(!html.contains(HASH_NO_CHAT_NOTE), "got: {html}");
}

// ---- the status page ----

// The hash provider asks Azure nothing: those two checks are skipped, and a skipped check is
// not a failure.
#[tokio::test]
async fn the_status_checks_pass_with_the_hash_provider_and_a_running_qdrant() {
    stored("web_status_hash").await;
    let state = hash_state("web_status_hash").await;

    let (status, html) = run_checks(state).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(badge_of(&html, "Settings"), "ok");
    assert_eq!(badge_of(&html, "Qdrant"), "ok");
    assert_eq!(badge_of(&html, "Embeddings"), "skip");
    assert_eq!(badge_of(&html, "Chat"), "skip");
    assert!(html.contains("All checks passed."), "got: {html}");
}

// With Azure the button asks it once for an embedding and once for an answer.
#[tokio::test]
async fn the_status_checks_ask_azure_once_each() {
    stored("web_status_azure").await;
    let answer = json!({"summary": "Connection test.", "unable_to_answer": true, "steps": []});
    let azure = azure(model_says(&answer), 1).await;
    let state = azure_state("web_status_azure", &azure).await;

    let (status, html) = run_checks(state).await;

    assert_eq!(status, StatusCode::OK);
    for name in ["Settings", "Qdrant", "Embeddings", "Chat"] {
        assert_eq!(badge_of(&html, name), "ok", "{name}: {html}");
    }
    assert!(html.contains("All checks passed."), "got: {html}");
}

// A failed check is shown with what to do, and the request itself still succeeds.
#[tokio::test]
async fn a_rejected_chat_deployment_fails_its_check_with_a_hint() {
    stored("web_status_401").await;
    let rejected = azure_rejects(401, "401", "Access denied due to invalid subscription key.");
    let azure = azure(rejected, 1).await;
    let state = azure_state("web_status_401", &azure).await;

    let (status, html) = run_checks(state).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(badge_of(&html, "Embeddings"), "ok");
    assert_eq!(badge_of(&html, "Chat"), "fail");
    assert!(html.contains(r#"class="hint""#), "got: {html}");
    assert!(html.contains("1 check failed."), "got: {html}");
}

// ---- the time limit ----

// A model that takes 5 s to answer, and a limit of 1 s: the page says it took too long, after
// about the limit and not after the model.
#[tokio::test]
async fn a_slow_model_is_stopped_at_the_time_limit() {
    stored("web_slow_model").await;
    let answer = json!({"summary": "Too late.", "unable_to_answer": true, "steps": []});
    let azure = azure(model_says(&answer).set_delay(Duration::from_secs(5)), 1).await;
    let args = args("web_slow_model", ProviderKind::Azure, Some(&azure));
    let app = App::connect(args, AzureUse::EmbeddingsAndChat)
        .await
        .unwrap();
    let state = Arc::new(AppState {
        app,
        docs_dir: None,
        ask_timeout: Duration::from_secs(1),
    });

    let started = Instant::now();
    let (status, html) = ask(state, &[("question", TEXTS[0])]).await;

    assert!(
        started.elapsed() < Duration::from_secs(4),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert!(html.contains("The answer took too long."), "got: {html}");
    assert!(html.contains("stopped after 1 seconds"), "got: {html}");
    assert!(!html.contains("Too late."), "got: {html}");
}
