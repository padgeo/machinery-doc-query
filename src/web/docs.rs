//! The PDFs behind the sources. With `serve --docs-dir <folder>` (the folder that was ingested),
//! the files in it are served under `/docs/`, and a source becomes a link that opens its PDF at
//! the cited page: `/docs/<file>#page=<page>`, which the PDF viewers of Chrome and Firefox follow.
//!
//! Only PDFs are served, so pointing `--docs-dir` at a folder that also holds a `.env` file or
//! other notes gives nothing else away. `ServeDir` refuses paths that leave the folder.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use axum::{
    Router,
    extract::Request,
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use tower_http::services::ServeDir;

/// Where the docs are served.
pub const DOCS_PREFIX: &str = "/docs";

/// The folder given to `--docs-dir`, as an absolute path without links, so that the address
/// printed and the files served do not change if the working folder does. It has to exist and
/// be a folder: a typo is reported at startup, not as a broken link later.
pub fn open_docs_dir(given: &Path) -> Result<PathBuf> {
    let dir = given
        .canonicalize()
        .with_context(|| format!("Cannot open the docs folder {}", given.display()))?;
    if !dir.is_dir() {
        bail!(
            "The docs folder {} is a file, not a folder. Give the folder that was ingested.",
            given.display()
        );
    }
    Ok(dir)
}

/// The link that opens `file` at `page`, for a `source_file` as ingest stores it: relative to
/// the ingested folder. Each part of the path is percent-encoded on its own, so names with
/// spaces, `#`, `%` or `?` keep working and `/` still separates folders.
///
/// `None` when the path cannot be a file inside the folder: an absolute path, `..`, or a name
/// that is not UTF-8.
pub fn doc_href(file: &Path, page: usize) -> Option<String> {
    Some(format!("{}#page={page}", url_path(DOCS_PREFIX, file)?))
}

/// The path of a URL for `file` under `prefix`, encoded and checked as `doc_href` says.
pub(super) fn url_path(prefix: &str, file: &Path) -> Option<String> {
    let mut url = url::Url::parse("http://docs.invalid/").expect("a valid base");
    {
        let mut segments = url.path_segments_mut().expect("an http URL has segments");
        segments.clear();
        segments.push(&prefix[1..]);
        let mut parts = 0;
        for component in file.components() {
            match component {
                Component::Normal(part) => segments.push(part.to_str()?),
                Component::CurDir => continue,
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
            };
            parts += 1;
        }
        if parts == 0 {
            return None;
        }
    }
    Some(url.path().to_owned())
}

/// The routes under `/docs`: the PDFs of `dir`, and a 404 for everything else.
pub fn docs_router<S: Clone + Send + Sync + 'static>(dir: &Path) -> Router<S> {
    Router::new()
        .fallback_service(ServeDir::new(dir))
        .layer(middleware::from_fn(only_pdfs))
}

// Anything that does not end in `.pdf` is not found, before `ServeDir` looks at the disk.
async fn only_pdfs(request: Request, next: Next) -> Response {
    if request.uri().path().to_ascii_lowercase().ends_with(".pdf") {
        next.run(request).await
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, io};

    use axum::body::Body;
    use http_body_util::BodyExt;
    use rstest::rstest;
    use tempfile::TempDir;
    use tower::ServiceExt;

    use super::*;

    // ---- doc_href ----

    #[rstest]
    #[case::plain("boiler.pdf", 3, "/docs/boiler.pdf#page=3")]
    #[case::nested("manuals/pumps/p1.pdf", 1, "/docs/manuals/pumps/p1.pdf#page=1")]
    #[case::a_space("pump manual.pdf", 7, "/docs/pump%20manual.pdf#page=7")]
    #[case::a_hash("model #2.pdf", 2, "/docs/model%20%232.pdf#page=2")]
    #[case::a_percent("100% safe.pdf", 1, "/docs/100%25%20safe.pdf#page=1")]
    #[case::a_question_mark("why?.pdf", 1, "/docs/why%3F.pdf#page=1")]
    #[case::a_plus_stays("a+b.pdf", 4, "/docs/a+b.pdf#page=4")]
    #[case::a_dot_folder("./boiler.pdf", 3, "/docs/boiler.pdf#page=3")]
    #[case::not_ascii("Kessel/Überdruck.pdf", 5, "/docs/Kessel/%C3%9Cberdruck.pdf#page=5")]
    fn doc_href_encodes_each_part_of_the_path(
        #[case] file: &str,
        #[case] page: usize,
        #[case] expected: &str,
    ) {
        assert_eq!(doc_href(Path::new(file), page).as_deref(), Some(expected));
    }

    #[rstest]
    #[case::absolute("/etc/passwd")]
    #[case::leaves_the_folder("../secrets.pdf")]
    #[case::leaves_it_halfway("manuals/../../secrets.pdf")]
    #[case::empty("")]
    fn doc_href_refuses_a_path_outside_the_folder(#[case] file: &str) {
        assert_eq!(doc_href(Path::new(file), 1), None);
    }

    // ---- open_docs_dir ----

    #[test]
    fn the_docs_folder_is_made_absolute() {
        let folder = TempDir::new().unwrap();
        let dir = open_docs_dir(folder.path()).unwrap();
        assert!(dir.is_absolute());
        assert_eq!(dir, folder.path().canonicalize().unwrap());
    }

    #[test]
    fn a_missing_docs_folder_is_an_error_that_names_it() {
        let folder = TempDir::new().unwrap();
        let missing = folder.path().join("manualz");

        let err = open_docs_dir(&missing).unwrap_err();

        let chain = format!("{err:#}");
        assert!(
            chain.starts_with(&format!(
                "Cannot open the docs folder {}",
                missing.display()
            )),
            "got: {chain}"
        );
        assert!(
            err.root_cause()
                .downcast_ref::<io::Error>()
                .is_some_and(|err| err.kind() == io::ErrorKind::NotFound),
            "got: {chain}"
        );
    }

    #[test]
    fn a_file_is_not_a_docs_folder() {
        let folder = TempDir::new().unwrap();
        let file = folder.path().join("boiler.pdf");
        fs::write(&file, "%PDF").unwrap();

        let err = open_docs_dir(&file).unwrap_err();

        assert!(
            err.to_string().contains("is a file, not a folder"),
            "got: {err}"
        );
    }

    // ---- the routes ----

    // A docs folder with a PDF in it, a subfolder, and files that must never be served: one
    // inside the folder that is not a PDF, and one next to the folder.
    struct Docs {
        root: TempDir,
    }

    impl Docs {
        fn new() -> Docs {
            let root = TempDir::new().unwrap();
            let docs = root.path().join("docs");
            fs::create_dir_all(docs.join("pump manuals")).unwrap();
            fs::write(docs.join("boiler.pdf"), "%PDF-boiler").unwrap();
            fs::write(docs.join("pump manuals/p #1.pdf"), "%PDF-pump").unwrap();
            fs::write(docs.join("Upper.PDF"), "%PDF-upper").unwrap();
            fs::write(docs.join(".env"), "AZURE_OPENAI_API_KEY=secret").unwrap();
            fs::write(docs.join("notes.txt"), "notes").unwrap();
            fs::write(root.path().join("outside.pdf"), "%PDF-outside").unwrap();
            Docs { root }
        }

        async fn get(&self, uri: &str) -> (StatusCode, Option<String>, String) {
            let router =
                Router::new().nest(DOCS_PREFIX, docs_router(&self.root.path().join("docs")));
            let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
            let response = router.oneshot(request).await.unwrap();
            let status = response.status();
            let content_type = response
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .map(|value| value.to_str().unwrap().to_owned());
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            (
                status,
                content_type,
                String::from_utf8_lossy(&bytes).into_owned(),
            )
        }
    }

    #[tokio::test]
    async fn a_pdf_is_served_as_a_pdf() {
        let (status, content_type, body) = Docs::new().get("/docs/boiler.pdf").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type.as_deref(), Some("application/pdf"));
        assert_eq!(body, "%PDF-boiler");
    }

    // The link doc_href makes is the one that is served.
    #[tokio::test]
    async fn the_link_of_a_name_with_a_space_and_a_hash_is_served() {
        let href = doc_href(Path::new("pump manuals/p #1.pdf"), 4).unwrap();
        let path = href.split_once("#page=").unwrap().0;

        let (status, _, body) = Docs::new().get(path).await;

        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(body, "%PDF-pump");
    }

    #[tokio::test]
    async fn the_pdf_extension_is_matched_in_any_case() {
        let (status, _, body) = Docs::new().get("/docs/Upper.PDF").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "%PDF-upper");
    }

    #[rstest]
    #[case::not_a_pdf("/docs/notes.txt")]
    #[case::the_env_file("/docs/.env")]
    #[case::the_folder("/docs/")]
    #[case::a_missing_pdf("/docs/missing.pdf")]
    #[case::out_of_the_folder("/docs/../outside.pdf")]
    #[case::out_of_the_folder_encoded("/docs/%2e%2e/outside.pdf")]
    #[case::out_of_the_folder_with_an_encoded_slash("/docs/..%2foutside.pdf")]
    #[case::an_absolute_path("/docs//etc/passwd.pdf")]
    #[tokio::test]
    async fn nothing_else_is_served(#[case] uri: &str) {
        let (status, _, body) = Docs::new().get(uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri} gave: {body}");
        assert!(
            !body.contains("%PDF") && !body.contains("secret"),
            "got: {body}"
        );
    }
}
