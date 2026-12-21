//! The web interface: `machinery-doc-query serve`. A small server that shows HTML pages made
//! from templates in `templates/`, with htmx (baked into the binary) for the parts that update
//! without reloading the page.
//!
//! The server holds one `App`, connected at startup, and shares it between requests.

use std::{future::Future, io, net::SocketAddr, sync::Arc};

use askama::Template;
use askama_web::WebTemplate;
use axum::{
    Router,
    http::header::{self, HeaderValue},
    response::IntoResponse,
    routing::get,
};
use tokio::net::TcpListener;

use crate::app::App;

/// htmx 2.0.11, the minified release file. It is served by the binary itself, so the page works
/// offline and asks no third party for anything.
pub const HTMX: &str = include_str!("../../assets/htmx.min.js");

/// What every request can reach.
pub struct AppState {
    pub app: App,
}

/// Every route of the server.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(ask_page))
        .route("/health", get(health))
        .route("/assets/htmx.min.js", get(htmx))
        .with_state(state)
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
             Anyone who can open the page can ask questions, which uses your Azure OpenAI \
             tokens. Use --bind 127.0.0.1:3000 to keep it on this machine."
        ))
    }
}

#[derive(Template, WebTemplate)]
#[template(path = "ask.html")]
struct AskPage;

async fn ask_page() -> AskPage {
    AskPage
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
        let args = ConnectionArgs {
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
        };
        let app = App::new(args, AzureUse::Nothing).expect("the hash provider needs no setting");
        Arc::new(AppState { app })
    }

    // The status, the content type and the body of one request.
    async fn send(method: &str, uri: &str) -> (StatusCode, Option<String>, String) {
        let request = Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap();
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

    #[rstest]
    #[case::unknown_page("GET", "/nothing-here", StatusCode::NOT_FOUND)]
    #[case::unknown_asset("GET", "/assets/htmx.js", StatusCode::NOT_FOUND)]
    #[case::wrong_method("POST", "/health", StatusCode::METHOD_NOT_ALLOWED)]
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
}
