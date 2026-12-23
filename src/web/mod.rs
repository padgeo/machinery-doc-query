//! The web interface: `machinery-doc-query serve`. A small server that shows HTML pages made
//! from templates in `templates/`, with htmx (baked into the binary) for the parts that update
//! without reloading the page.
//!
//! The server holds one `App`, connected at startup, and shares it between requests.

mod docs;
mod page_images;
mod step_figures;
mod upload;
mod views;

use std::{future::Future, io, net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use axum::{
    Form, Router,
    extract::State,
    http::{
        HeaderMap, StatusCode,
        header::{self, HeaderValue},
    },
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use tokio::net::TcpListener;
use tower_http::trace::{DefaultMakeSpan, DefaultOnResponse, TraceLayer};
use tracing::Level;

use crate::{
    answer::Answer,
    app::{App, Asked},
};
pub use docs::{doc_href, open_docs_dir};
use page_images::PageImages;
use step_figures::DrawnSources;
use views::{AnswerFragment, AnswerView, AskPage, ReportFragment, ReportView, StatusPage};

/// htmx 2.0.11, the minified release file. It is served by the binary itself, so the page works
/// offline and asks no third party for anything.
pub const HTMX: &str = include_str!("../../assets/htmx.min.js");

/// What every request can reach.
pub struct AppState {
    pub app: App,
    /// The ingested folder, from `--docs-dir` and checked by `open_docs_dir`. With it, the PDFs
    /// and images of their pages are served and the sources are links; without it, the sources are plain text.
    pub docs_dir: Option<PathBuf>,
    /// Draws the pages of the PDFs in `docs_dir`.
    page_images: Option<PageImages>,
    /// How long a question may take before the page gives up on it: `--web-timeout-secs`.
    pub ask_timeout: Duration,
    /// Held while an upload is being ingested, so that only one runs at a time.
    upload_lock: tokio::sync::Mutex<()>,
}

impl AppState {
    pub fn new(app: App, docs_dir: Option<PathBuf>, ask_timeout: Duration) -> AppState {
        AppState {
            app,
            page_images: docs_dir.as_deref().map(PageImages::new),
            docs_dir,
            ask_timeout,
            upload_lock: tokio::sync::Mutex::new(()),
        }
    }
}

/// How long a question may take by default. The CLI can wait out every retry of every request
/// (minutes in the worst case); a person at a browser cannot.
pub const DEFAULT_ASK_TIMEOUT: Duration = Duration::from_secs(90);

/// Every route of the server.
pub fn router(state: Arc<AppState>) -> Router {
    let mut router = Router::new()
        .route("/", get(ask_page))
        .route("/ask", post(ask))
        .route("/status", get(status_page))
        .route("/status/check", post(status_check))
        .route(
            "/upload",
            get(upload::page)
                .post(upload::upload)
                .layer(axum::extract::DefaultBodyLimit::max(
                    upload::MAX_UPLOAD_BYTES,
                )),
        )
        .route("/health", get(health))
        .route("/assets/htmx.min.js", get(htmx));
    if let Some(dir) = &state.docs_dir {
        router = router.nest(docs::DOCS_PREFIX, docs::docs_router(dir));
    }
    if let Some(images) = &state.page_images {
        router = router.nest(
            page_images::PAGE_IMAGES_PREFIX,
            page_images::page_images_router(images.clone()),
        );
    }
    // One log line per request when it ends, with the method, the path, the status and how
    // long it took, at level INFO: shown with RUST_LOG=info, hidden by default. Form bodies, and
    // so the questions, are not logged. A failed request is not logged a second time: `ask`
    // logs the error itself, with its causes.
    let request_log = TraceLayer::new_for_http()
        .make_span_with(DefaultMakeSpan::new().level(Level::INFO))
        .on_response(DefaultOnResponse::new().level(Level::INFO))
        .on_failure(());
    router.with_state(state).layer(request_log)
}

/// Answers requests on `listener` until `shutdown` completes, then lets the requests that are
/// running finish.
pub async fn serve(
    listener: TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> io::Result<()> {
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown)
        .await
}

/// A warning when `addr` lets other machines in. There is no login, so anyone who can reach
/// the page can ask questions, and with the azure provider every question costs tokens.
pub fn bind_warning(addr: &SocketAddr) -> Option<String> {
    if addr.ip().is_loopback() {
        None
    } else {
        Some(format!(
            "Warning: {addr} can be reached from other machines, and there is no login. \
             Anyone who can open the page can ask questions, and with Azure OpenAI each \
             question costs tokens. Use --bind 127.0.0.1:3000 to keep it on this machine."
        ))
    }
}

async fn ask_page() -> AskPage {
    AskPage::empty()
}

async fn status_page() -> StatusPage {
    StatusPage { report: None }
}

/// Runs every `doctor` check with the server's settings and shows the report: htmx gets only
/// the report, a browser without JavaScript the whole page. A failed check is part of the
/// report, not an error of the request, so the status is 200 either way.
async fn status_check(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let report = ReportView::from_report(&state.app.doctor().await);
    if headers.contains_key("hx-request") {
        ReportFragment { report }.into_response()
    } else {
        StatusPage {
            report: Some(report),
        }
        .into_response()
    }
}

/// How many passages are found when the form does not say: the default of `query --top-k`.
pub const DEFAULT_TOP_K: u64 = 5;

/// The ask form as it is sent. Every field may be missing: the checkbox is only sent when it
/// is ticked, and `top_k` is an advanced field that the page does not show yet.
#[derive(Debug, Default, Deserialize)]
pub struct AskForm {
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub retrieval_only: Option<String>,
    #[serde(default)]
    pub top_k: Option<String>,
}

/// A question that can be asked.
#[derive(Debug, PartialEq)]
pub struct AskRequest {
    pub question: String,
    pub retrieval_only: bool,
    pub top_k: u64,
}

/// Checks the form the way `query` checks its arguments: a blank question, or a `top_k` that is
/// not from 1 to 65535, is refused before anything is asked. The question is kept as it was
/// typed. A blank `top_k` means `DEFAULT_TOP_K`.
pub fn read_form(form: &AskForm) -> Result<AskRequest, String> {
    if form.question.trim().is_empty() {
        return Err("Type a question first.".to_owned());
    }
    let top_k = match form.top_k.as_deref().map(str::trim) {
        None | Some("") => DEFAULT_TOP_K,
        Some(given) => match given.parse::<u16>() {
            Ok(top_k) if top_k > 0 => u64::from(top_k),
            _ => {
                return Err(format!(
                    "The number of passages has to be a whole number from 1 to 65535, not \"{given}\"."
                ));
            }
        },
    };
    Ok(AskRequest {
        question: form.question.clone(),
        retrieval_only: form.retrieval_only.is_some(),
        top_k,
    })
}

/// Answers the ask form. htmx sends `HX-Request` and gets only the answer, to put under the
/// form; without JavaScript the browser gets the whole page with the answer in it. A form
/// problem is a 422 and a failure a 500, both with a fragment that says what went wrong; the
/// failure is logged too. A question that takes longer than `ask_timeout` is stopped (the
/// requests it was waiting for are dropped) and is a 504 that says so.
async fn ask(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Form(form): Form<AskForm>,
) -> Response {
    let (status, view) = match read_form(&form) {
        Err(message) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            AnswerView::FormProblem { message },
        ),
        Ok(request) => {
            let asking = state
                .app
                .ask(&request.question, request.top_k, request.retrieval_only);
            match tokio::time::timeout(state.ask_timeout, asking).await {
                Ok(Ok(asked)) => {
                    let drawings = drawings_in(&state, &asked).await;
                    (
                        StatusCode::OK,
                        AnswerView::from_asked(asked, state.docs_dir.is_some(), &drawings),
                    )
                }
                Ok(Err(err)) => {
                    tracing::error!("Could not answer a question: {err:#}");
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        AnswerView::from_error(&err),
                    )
                }
                Err(_) => {
                    let seconds = state.ask_timeout.as_secs();
                    tracing::warn!("Stopped a question after {seconds} s");
                    (StatusCode::GATEWAY_TIMEOUT, AnswerView::TooSlow { seconds })
                }
            }
        }
    };
    if headers.contains_key("hx-request") {
        (status, AnswerFragment { view }).into_response()
    } else {
        let page = AskPage {
            question: form.question,
            retrieval_only: form.retrieval_only.is_some(),
            answer: Some(view),
        };
        (status, page).into_response()
    }
}

/// The sources whose page has a drawing. None without `--docs-dir`.
async fn drawings_in(state: &AppState, asked: &Asked) -> DrawnSources {
    match (&state.page_images, asked) {
        (Some(images), Asked::Answer(Answer::Steps { sources, .. })) => {
            images.with_drawings(sources).await
        }
        _ => DrawnSources::new(),
    }
}

async fn health() -> &'static str {
    "ok"
}

async fn htmx() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/javascript; charset=utf-8"),
        )],
        HTMX,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cli::{ConnectionArgs, ProviderKind},
        config::AzureUse,
    };
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use http_body_util::BodyExt;
    use rstest::rstest;
    use tower::ServiceExt;

    // The hash provider and a Qdrant that is never contacted: none of these routes asks the
    // `App` anything, and `App::new` connects to nothing.
    fn state() -> Arc<AppState> {
        let app = App::new(connection_args(), AzureUse::Nothing)
            .expect("the hash provider needs no setting");
        Arc::new(AppState::new(app, None, DEFAULT_ASK_TIMEOUT))
    }

    fn connection_args() -> ConnectionArgs {
        ConnectionArgs {
            endpoint: None,
            api_key: None,
            api_version: "2024-08-01-preview".to_string(),
            embedding_deployment: None,
            chat_deployment: None,
            qdrant_url: "http://127.0.0.1:1".to_string(),
            qdrant_api_key: None,
            qdrant_collection: "machinery_docs".to_string(),
            embedding_dimensions: 8,
            provider_kind: ProviderKind::Hash,
            request_timeout_secs: 120,
            max_attempts: 5,
            local_ai_url: None,
            local_embedding_model: None,
            local_chat_model: None,
        }
    }

    // The status, the content type and the body of one request.
    async fn send(method: &str, uri: &str) -> (StatusCode, Option<String>, String) {
        let request = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        respond(request).await
    }

    // The ask form, sent the way a browser sends it, by htmx or without JavaScript.
    async fn post_form(form: &str, htmx: bool) -> (StatusCode, Option<String>, String) {
        let mut request = Request::builder()
            .method("POST")
            .uri("/ask")
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
        if htmx {
            request = request.header("HX-Request", "true");
        }
        respond(request.body(Body::from(form.to_owned())).unwrap()).await
    }

    async fn respond(request: Request<Body>) -> (StatusCode, Option<String>, String) {
        let response = router(state()).oneshot(request).await.unwrap();
        let status = response.status();
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .map(|value| value.to_str().unwrap().to_owned());
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (
            status,
            content_type,
            String::from_utf8(bytes.to_vec()).unwrap(),
        )
    }

    #[tokio::test]
    async fn health_says_ok() {
        let (status, _, body) = send("GET", "/health").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "ok");
    }

    #[tokio::test]
    async fn htmx_is_served_from_the_binary_as_javascript() {
        let (status, content_type, body) = send("GET", "/assets/htmx.min.js").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            content_type.as_deref(),
            Some("text/javascript; charset=utf-8")
        );
        assert_eq!(body, HTMX);
    }

    // A check that the file in assets/ is the release it claims to be, not an empty or
    // truncated download.
    #[test]
    fn the_baked_in_htmx_is_version_2() {
        assert!(HTMX.starts_with("var htmx="), "not htmx.min.js");
        assert!(HTMX.contains(r#"version:"2.0.11""#), "not htmx 2.0.11");
    }

    #[tokio::test]
    async fn the_ask_page_has_the_form_and_loads_htmx_from_the_server() {
        let (status, content_type, body) = send("GET", "/").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type.as_deref(), Some("text/html; charset=utf-8"));
        assert!(body.starts_with("<!DOCTYPE html>"), "got: {body}");
        assert!(
            body.contains(r#"<script src="/assets/htmx.min.js"></script>"#),
            "got: {body}"
        );
        assert!(
            body.contains(r#"<form method="post" action="/ask""#),
            "the form works without JavaScript too: {body}"
        );
        assert!(body.contains(r#"hx-post="/ask""#), "got: {body}");
        assert!(body.contains(r#"name="question""#), "got: {body}");
        assert!(body.contains(r#"id="answer""#), "got: {body}");
        assert!(
            !body.contains("https://"),
            "no third-party requests: {body}"
        );
    }

    // ---- the ask form ----

    fn form(question: &str, retrieval_only: Option<&str>, top_k: Option<&str>) -> AskForm {
        AskForm {
            question: question.to_owned(),
            retrieval_only: retrieval_only.map(str::to_owned),
            top_k: top_k.map(str::to_owned),
        }
    }

    #[test]
    fn a_question_alone_finds_five_passages_and_asks_the_model() {
        assert_eq!(
            read_form(&form("  How do I drain it? ", None, None)),
            Ok(AskRequest {
                question: "  How do I drain it? ".to_owned(),
                retrieval_only: false,
                top_k: DEFAULT_TOP_K,
            })
        );
    }

    #[rstest]
    #[case::blank(Some(""), 5)]
    #[case::spaces(Some("  "), 5)]
    #[case::smallest(Some("1"), 1)]
    #[case::with_spaces(Some(" 8 "), 8)]
    #[case::largest(Some("65535"), 65535)]
    fn top_k_is_read_from_the_form(#[case] given: Option<&str>, #[case] expected: u64) {
        let request = read_form(&form("q", None, given)).unwrap();
        assert_eq!(request.top_k, expected);
    }

    #[rstest]
    #[case::zero("0")]
    #[case::too_large("65536")]
    #[case::negative("-1")]
    #[case::not_a_number("many")]
    fn a_top_k_outside_1_to_65535_is_refused(#[case] given: &str) {
        let problem = read_form(&form("q", None, Some(given))).unwrap_err();
        assert!(problem.contains("from 1 to 65535"), "got: {problem}");
        assert!(problem.contains(given), "got: {problem}");
    }

    #[test]
    fn the_ticked_checkbox_asks_for_the_passages_only() {
        let request = read_form(&form("q", Some("true"), None)).unwrap();
        assert!(request.retrieval_only);
    }

    #[rstest]
    #[case::empty("")]
    #[case::spaces("   ")]
    #[case::newlines("\n\t")]
    fn a_blank_question_is_refused(#[case] question: &str) {
        assert_eq!(
            read_form(&form(question, None, None)),
            Err("Type a question first.".to_owned())
        );
    }

    // ---- POST /ask without Qdrant ----

    // htmx gets only the fragment: the problem, with no page around it.
    #[tokio::test]
    async fn a_blank_question_gets_a_422_fragment_and_nothing_is_asked() {
        let (status, content_type, body) = post_form("question=++", true).await;

        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(content_type.as_deref(), Some("text/html; charset=utf-8"));
        assert!(body.contains("Type a question first."), "got: {body}");
        assert!(!body.contains("<form"), "a fragment, not the page: {body}");
    }

    // Without JavaScript the browser gets the whole page back, with the problem in it.
    #[tokio::test]
    async fn without_htmx_the_whole_page_comes_back() {
        let (status, _, body) = post_form("question=&retrieval_only=true", false).await;

        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(body.starts_with("<!DOCTYPE html>"), "got: {body}");
        assert!(body.contains("<form"), "got: {body}");
        assert!(body.contains("Type a question first."), "got: {body}");
        assert!(
            body.contains(" checked"),
            "the checkbox stays ticked: {body}"
        );
    }

    #[tokio::test]
    async fn a_missing_question_field_is_a_blank_question() {
        let (status, _, body) = post_form("", true).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(body.contains("Type a question first."), "got: {body}");
    }

    // The state's Qdrant is a port nobody listens on, so asking fails: a 500 with the error
    // chain, escaped, instead of a crash or an empty answer.
    #[tokio::test]
    async fn a_failure_gets_a_500_fragment_with_the_error() {
        let (status, _, body) = post_form("question=How+do+I+drain+it%3F", true).await;

        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(body.contains(r#"class="error""#), "got: {body}");
        assert!(body.contains("Error:"), "got: {body}");
        assert!(!body.contains("<form"), "a fragment, not the page: {body}");
    }

    #[tokio::test]
    async fn without_htmx_a_failure_keeps_the_question_in_the_page() {
        let (status, _, body) = post_form("question=How+do+I+drain+it%3F", false).await;

        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(
            body.contains(r#"value="How do I drain it?""#),
            "got: {body}"
        );
        assert!(body.contains(r#"class="error""#), "got: {body}");
    }

    // ---- the time limit ----

    // A Qdrant that takes the connection and never answers, so a question waits forever: the
    // listener is kept, and nothing reads from it.
    #[tokio::test]
    async fn a_question_that_takes_too_long_is_stopped_with_a_504() {
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let app = App::new(
            ConnectionArgs {
                qdrant_url: format!("http://{}", silent.local_addr().unwrap()),
                ..connection_args()
            },
            AzureUse::Nothing,
        )
        .unwrap();
        let state = Arc::new(AppState::new(app, None, Duration::from_millis(300)));
        let request = Request::builder()
            .method("POST")
            .uri("/ask")
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .header("HX-Request", "true")
            .body(Body::from("question=How+do+I+drain+it%3F"))
            .unwrap();

        let started = std::time::Instant::now();
        let response =
            tokio::time::timeout(Duration::from_secs(10), router(state).oneshot(request))
                .await
                .expect("the time limit stopped nothing")
                .unwrap();

        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(body.contains("The answer took too long."), "got: {body}");
        assert!(body.contains("--web-timeout-secs"), "got: {body}");
        drop(silent);
    }

    // ---- the status page ----

    // Loading the page runs nothing. If it did, the Qdrant of the state (a closed port) would
    // show as a failed check.
    #[tokio::test]
    async fn the_status_page_runs_no_check() {
        let (status, content_type, body) = send("GET", "/status").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type.as_deref(), Some("text/html; charset=utf-8"));
        assert!(body.contains("Run checks"), "got: {body}");
        assert!(!body.contains(r#"class="badge"#), "a check ran: {body}");
        // The models can be in Azure or on the user's own server, and the page is the same.
        assert!(body.contains("requests to the models"), "got: {body}");
        assert!(!body.contains("Azure"), "got: {body}");
    }

    async fn run_checks(htmx: bool) -> (StatusCode, String) {
        let mut request = Request::builder().method("POST").uri("/status/check");
        if htmx {
            request = request.header("HX-Request", "true");
        }
        let (status, _, body) = respond(request.body(Body::empty()).unwrap()).await;
        (status, body)
    }

    // The hash provider makes no request to Azure, and Qdrant is a closed port: the settings
    // pass, Qdrant fails, and the Azure checks are skipped. A failed check is still a 200.
    #[tokio::test]
    async fn the_button_runs_every_check_and_htmx_gets_the_report() {
        let (status, body) = run_checks(true).await;

        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains("<form"), "a fragment, not the page: {body}");
        let order: Vec<_> = ["Settings", "Qdrant", "Embeddings", "Chat"]
            .iter()
            .map(|name| body.find(&format!("<th>{name}</th>")).expect(name))
            .collect();
        assert!(order.is_sorted(), "out of order: {body}");
        assert!(body.contains(r#"class="badge ok">OK<"#), "got: {body}");
        assert!(
            body.contains(r#"class="badge fail">Failed<"#),
            "got: {body}"
        );
        assert!(
            body.contains(r#"class="badge skip">Skipped<"#),
            "got: {body}"
        );
        assert!(
            body.contains("http://127.0.0.1:1"),
            "names the Qdrant: {body}"
        );
        assert!(body.contains("1 check failed."), "got: {body}");
    }

    #[tokio::test]
    async fn without_htmx_the_report_comes_in_the_page() {
        let (status, body) = run_checks(false).await;

        assert_eq!(status, StatusCode::OK);
        assert!(body.starts_with("<!DOCTYPE html>"), "got: {body}");
        assert!(body.contains("Run checks"), "got: {body}");
        assert!(body.contains("1 check failed."), "got: {body}");
    }

    // ---- the PDFs ----

    // Without --docs-dir nothing is served under /docs, not even a PDF in the working folder.
    #[tokio::test]
    async fn without_a_docs_folder_no_pdf_is_served() {
        let (status, _, _) = send("GET", "/docs/boiler.pdf").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn with_a_docs_folder_its_pdfs_are_served() {
        let folder = tempfile::TempDir::new().unwrap();
        std::fs::write(folder.path().join("boiler.pdf"), "%PDF-boiler").unwrap();
        let state = Arc::new(AppState::new(
            Arc::into_inner(state()).unwrap().app,
            Some(open_docs_dir(folder.path()).unwrap()),
            DEFAULT_ASK_TIMEOUT,
        ));
        let request = Request::builder()
            .uri("/docs/boiler.pdf")
            .body(Body::empty())
            .unwrap();

        let response = router(state).oneshot(request).await.unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&bytes[..], b"%PDF-boiler");
    }

    // The page images come and go with the PDFs.
    #[tokio::test]
    async fn page_images_are_served_only_with_a_docs_folder() {
        let uri = "/page-images/boiler.pdf?page=1&size=thumbnail";
        let (status, _, _) = send("GET", uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let pdfs = crate::pdf::gen_fixture_pdfs::TestPdfs::generate();
        let folder = tempfile::tempdir().unwrap();
        std::fs::copy(
            pdfs.path(crate::pdf::gen_fixture_pdfs::BOILER),
            folder.path().join("boiler.pdf"),
        )
        .unwrap();
        let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
        let response = router(state_with_docs(folder.path()))
            .oneshot(request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn the_drawings_of_an_answer_are_looked_up_only_with_a_docs_folder() {
        use crate::{
            answer::Source,
            pdf::gen_fixture_pdfs::{curves, pdf_with_pages},
        };
        let folder = tempfile::tempdir().unwrap();
        let pdf = pdf_with_pages(&[&curves(60, 100.0, 100.0, 80.0)]);
        std::fs::write(folder.path().join("drawn.pdf"), pdf).unwrap();
        let asked = Asked::Answer(Answer::Steps {
            summary: String::new(),
            steps: vec![],
            sources: vec![Source {
                file: "drawn.pdf".into(),
                page: 1,
            }],
        });

        let found = drawings_in(&state_with_docs(folder.path()), &asked).await;
        assert_eq!(found, DrawnSources::from([(1, vec![])]));
        assert!(drawings_in(&state(), &asked).await.is_empty());
    }

    #[rstest]
    #[case::unknown_page("GET", "/nothing-here", StatusCode::NOT_FOUND)]
    #[case::unknown_asset("GET", "/assets/htmx.js", StatusCode::NOT_FOUND)]
    #[case::wrong_method("POST", "/health", StatusCode::METHOD_NOT_ALLOWED)]
    #[case::ask_is_a_post("GET", "/ask", StatusCode::METHOD_NOT_ALLOWED)]
    #[case::checks_need_the_button("GET", "/status/check", StatusCode::METHOD_NOT_ALLOWED)]
    #[tokio::test]
    async fn other_requests_are_refused(
        #[case] method: &str,
        #[case] uri: &str,
        #[case] expected: StatusCode,
    ) {
        let (status, _, _) = send(method, uri).await;
        assert_eq!(status, expected);
    }

    #[rstest]
    #[case::ipv4_loopback("127.0.0.1:3000")]
    #[case::another_loopback_address("127.0.0.2:3000")]
    #[case::ipv6_loopback("[::1]:3000")]
    fn loopback_addresses_need_no_warning(#[case] addr: SocketAddr) {
        assert_eq!(bind_warning(&addr), None);
    }

    #[rstest]
    #[case::every_interface("0.0.0.0:3000")]
    #[case::a_lan_address("192.168.1.20:8080")]
    #[case::every_ipv6_interface("[::]:3000")]
    fn other_addresses_are_warned_about(#[case] addr: SocketAddr) {
        let warning = bind_warning(&addr).expect("a warning");
        assert!(warning.starts_with("Warning: "), "got: {warning}");
        assert!(warning.contains(&addr.to_string()), "got: {warning}");
        assert!(warning.contains("no login"), "got: {warning}");
        // A local model costs nothing, so tokens are only named together with Azure.
        assert!(
            warning.contains("with Azure OpenAI each question costs tokens"),
            "got: {warning}"
        );
        assert!(warning.contains("--bind 127.0.0.1:3000"), "got: {warning}");
    }

    // A server on a real socket that stops when told to: what `serve` does on Ctrl-C.
    #[tokio::test]
    async fn serve_answers_until_it_is_told_to_stop() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve(listener, state(), async {
            stopped.await.ok();
        }));

        let body = http_get(addr, "/health").await;
        assert!(body.ends_with("\r\n\r\nok"), "got: {body}");

        stop.send(()).unwrap();
        let ended = tokio::time::timeout(std::time::Duration::from_secs(5), server).await;
        assert!(
            matches!(ended, Ok(Ok(Ok(())))),
            "the server did not stop cleanly: {ended:?}"
        );
    }

    // A plain HTTP/1.0 GET over a socket, so the test needs no HTTP client with features the
    // crate does not use. HTTP/1.0 closes the connection after the answer.
    async fn http_get(addr: SocketAddr, path: &str) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
        socket
            .write_all(format!("GET {path} HTTP/1.0\r\nHost: {addr}\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut answer = String::new();
        socket.read_to_string(&mut answer).await.unwrap();
        answer
    }

    // ---- uploads that are refused before anything is saved ----

    const BOUNDARY: &str = "test-boundary-7MA4YWxk";

    // A multipart form like a browser sends: one part per (file name, bytes) in field "files".
    fn multipart(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, bytes) in files {
            body.extend_from_slice(
                format!(
                    "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"files\"; \
                     filename=\"{name}\"\r\nContent-Type: application/pdf\r\n\r\n"
                )
                .as_bytes(),
            );
            body.extend_from_slice(bytes);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
        body
    }

    async fn upload_to(state: Arc<AppState>, body: Vec<u8>) -> (StatusCode, String) {
        let request = Request::builder()
            .method("POST")
            .uri("/upload")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={BOUNDARY}"),
            )
            .header("HX-Request", "true")
            .body(Body::from(body))
            .unwrap();
        let response = router(state).oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    fn state_with_docs(docs_dir: &std::path::Path) -> Arc<AppState> {
        let app = Arc::into_inner(state()).unwrap().app;
        Arc::new(AppState::new(
            app,
            Some(open_docs_dir(docs_dir).unwrap()),
            DEFAULT_ASK_TIMEOUT,
        ))
    }

    fn files_in(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    const A_PDF: &[u8] = b"%PDF-1.4\n%%EOF\n";

    #[tokio::test]
    async fn without_a_docs_folder_the_upload_page_says_how_to_turn_it_on() {
        let (status, _, body) = send("GET", "/upload").await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("--docs-dir"), "{body}");
        assert!(!body.contains(r#"type="file""#), "{body}");
    }

    #[tokio::test]
    async fn with_a_docs_folder_the_upload_page_has_the_file_picker() {
        let folder = tempfile::tempdir().unwrap();
        let request = Request::builder()
            .uri("/upload")
            .body(Body::empty())
            .unwrap();
        let response = router(state_with_docs(folder.path()))
            .oneshot(request)
            .await
            .unwrap();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(body.contains(r#"type="file" name="files""#), "{body}");
        assert!(body.contains(r#"enctype="multipart/form-data""#), "{body}");
    }

    #[tokio::test]
    async fn every_page_links_to_the_upload_page() {
        let (_, _, body) = send("GET", "/").await;
        assert!(body.contains(r#"<a href="/upload">"#), "{body}");
    }

    #[tokio::test]
    async fn an_upload_without_a_docs_folder_is_refused() {
        let (status, body) = upload_to(state(), multipart(&[("a.pdf", A_PDF)])).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(body.contains("--docs-dir"), "{body}");
    }

    #[tokio::test]
    async fn a_second_upload_while_one_runs_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let state = state_with_docs(folder.path());
        let _running = state.upload_lock.lock().await;
        let (status, body) = upload_to(state.clone(), multipart(&[("a.pdf", A_PDF)])).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(body.contains("Another upload"), "{body}");
        assert!(files_in(folder.path()).is_empty());
    }

    #[rstest]
    #[case::not_a_pdf_name(&[("a.pdf", A_PDF), ("notes.txt", b"hello".as_slice())], "is not a PDF")]
    #[case::not_pdf_bytes(&[("a.pdf", A_PDF), ("fake.pdf", b"<html>".as_slice())], "not a PDF file")]
    #[case::hidden_name(&[(".env.pdf", A_PDF)], "not a name")]
    #[case::no_file_chosen(&[("", b"".as_slice())], "Choose one or more")]
    #[tokio::test]
    async fn a_wrong_file_refuses_the_whole_upload(
        #[case] files: &[(&str, &[u8])],
        #[case] says: &str,
    ) {
        let folder = tempfile::tempdir().unwrap();
        let (status, body) = upload_to(state_with_docs(folder.path()), multipart(files)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(body.contains(says), "{body}");
        assert!(files_in(folder.path()).is_empty());
    }

    #[tokio::test]
    async fn a_refused_name_is_shown_as_text() {
        let folder = tempfile::tempdir().unwrap();
        let body = multipart(&[("<script>alert(1)<script>.txt", b"x")]);
        let (_, body) = upload_to(state_with_docs(folder.path()), body).await;
        assert!(!body.contains("<script>"), "{body}");
        assert!(body.contains("&#60;script&#62;alert(1)"), "{body}");
    }

    #[tokio::test]
    async fn an_upload_over_the_limit_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let mut big = A_PDF.to_vec();
        big.resize(upload::MAX_UPLOAD_BYTES + 1, b' ');
        let (status, body) = upload_to(
            state_with_docs(folder.path()),
            multipart(&[("big.pdf", &big)]),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(body.contains("too large"), "{body}");
        assert!(files_in(folder.path()).is_empty());
    }

    // Real manuals are often larger than the 2 MB axum allows by default. The second file is
    // refused by its name, so the first one must have been read in full to get that far.
    #[tokio::test]
    async fn an_upload_may_be_larger_than_an_ordinary_form() {
        let folder = tempfile::tempdir().unwrap();
        let mut manual = A_PDF.to_vec();
        manual.resize(5 * 1024 * 1024, b' ');
        let body = multipart(&[("manual.pdf", &manual), ("notes.txt", b"x".as_slice())]);
        let (status, body) = upload_to(state_with_docs(folder.path()), body).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert!(body.contains("notes.txt&#34; is not a PDF"), "{body}");
    }

    #[tokio::test]
    async fn a_larger_body_is_only_allowed_for_uploads() {
        let question = "a".repeat(3 * 1024 * 1024);
        let request = Request::builder()
            .method("POST")
            .uri("/ask")
            .header("content-type", "application/x-www-form-urlencoded")
            .body(Body::from(format!("question={question}")))
            .unwrap();
        let response = router(state()).oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }
}
