//! Pages of the manuals as images: `/page-images/<file>?page=<page>&size=thumbnail`, or
//! `size=enlarged`. Like `/docs`, this is only there with `serve --docs-dir <folder>`, and it
//! only reads PDFs inside that folder.
//!
//! Drawing a page takes far more work than sending a file, and a damaged PDF can take very long,
//! so only a few pages are drawn at once, a request gives up after a while, and the images drawn
//! last are kept in memory.

use std::{
    collections::VecDeque,
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::{Duration, SystemTime},
};

use axum::{
    Router,
    body::Bytes,
    extract::{Path as UrlPath, Query, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use serde::Deserialize;
use tokio::sync::{Semaphore, oneshot};

use crate::pdf::page_image::{PageImageError, PageImageSize, page_as_webp};

/// Where the page images are served.
pub const PAGE_IMAGES_PREFIX: &str = "/page-images";

/// How many pages are drawn at once, on a machine with at least as many cores.
const MAX_DRAWING: usize = 4;

/// How long a request waits for its image, the wait for its turn included.
const TIME_LIMIT: Duration = Duration::from_secs(20);

/// How much memory the kept images may take: about 100 large ones.
const MAX_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// The routes under `/page-images`, for the PDFs of `dir`.
pub fn page_images_router<S: Clone + Send + Sync + 'static>(dir: &Path) -> Router<S> {
    let cores = thread::available_parallelism().map_or(1, |cores| cores.get());
    router_for(PageImages {
        dir: dir.to_owned(),
        permits: Arc::new(Semaphore::new(cores.min(MAX_DRAWING))),
        time_limit: TIME_LIMIT,
        cache: Arc::new(Mutex::new(Cache::new(MAX_CACHE_BYTES))),
    })
}

fn router_for<S: Clone + Send + Sync + 'static>(images: PageImages) -> Router<S> {
    Router::new()
        .route("/{*file}", get(page_image))
        .with_state(images)
}

#[derive(Clone)]
struct PageImages {
    dir: PathBuf,
    permits: Arc<Semaphore>,
    time_limit: Duration,
    cache: Arc<Mutex<Cache>>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct Wanted {
    page: usize,
    size: PageImageSize,
}

async fn page_image(
    State(images): State<PageImages>,
    UrlPath(file): UrlPath<String>,
    Query(wanted): Query<Wanted>,
) -> Response {
    let Some(path) = pdf_in(&images.dir, &file) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match tokio::time::timeout(images.time_limit, images.get(path, wanted)).await {
        Ok(Ok(webp)) => ([(header::CONTENT_TYPE, "image/webp")], webp).into_response(),
        Ok(Err(status)) => status.into_response(),
        Err(_) => {
            tracing::warn!("Gave up waiting for page {} of {file}", wanted.page);
            StatusCode::SERVICE_UNAVAILABLE.into_response()
        }
    }
}

/// The path of `file` inside `dir`. `None` when it does not end in `.pdf`, or could leave the
/// folder: an absolute path or one with `..`. The same files as `/docs` serves.
fn pdf_in(dir: &Path, file: &str) -> Option<PathBuf> {
    let inside = Path::new(file)
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    (inside && file.to_ascii_lowercase().ends_with(".pdf")).then(|| dir.join(file))
}

impl PageImages {
    async fn get(&self, path: PathBuf, wanted: Wanted) -> Result<Bytes, StatusCode> {
        // Whatever keeps the file from being opened, for the browser it is not there.
        let metadata = tokio::fs::metadata(&path)
            .await
            .ok()
            .filter(|metadata| metadata.is_file())
            .ok_or(StatusCode::NOT_FOUND)?;
        let key = Key {
            path,
            modified: metadata.modified().ok(),
            len: metadata.len(),
            page: wanted.page,
            size: wanted.size,
        };
        if let Some(webp) = lock(&self.cache).get(&key) {
            return Ok(webp);
        }
        let permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
        // Another request may have drawn the same page while this one waited.
        if let Some(webp) = lock(&self.cache).get(&key) {
            return Ok(webp);
        }

        // Not `spawn_blocking`: the server waits for those when it stops, so a PDF that never
        // finishes would keep Ctrl-C from working. The permit goes along, so a page that is
        // still being drawn after its request gave up keeps counting towards the limit.
        let (sender, drawn) = oneshot::channel();
        let cache = self.cache.clone();
        thread::Builder::new()
            .name("page-image".to_owned())
            .spawn(move || {
                let _permit = permit;
                let result = draw(&key);
                if let Ok(webp) = &result {
                    lock(&cache).insert(key, webp.clone());
                }
                // Nobody listens any more when the request gave up.
                let _ = sender.send(result);
            })
            .map_err(|err| {
                tracing::error!("Could not start a thread to draw a page: {err}");
                StatusCode::INTERNAL_SERVER_ERROR
            })?;
        // Without a result the thread panicked, which is printed already.
        drawn
            .await
            .unwrap_or(Err(StatusCode::INTERNAL_SERVER_ERROR))
    }
}

fn draw(key: &Key) -> Result<Bytes, StatusCode> {
    let failed = |status, err: anyhow::Error| {
        tracing::warn!(
            "Could not draw page {} of {}: {err:#}",
            key.page,
            key.path.display()
        );
        status
    };
    let pdf = std::fs::read(&key.path)
        .map_err(|err| failed(StatusCode::INTERNAL_SERVER_ERROR, err.into()))?;
    page_as_webp(pdf, key.page, key.size)
        .map(Bytes::from)
        .map_err(|err| {
            let status = match err {
                PageImageError::NoSuchPage(_) => StatusCode::NOT_FOUND,
                PageImageError::UnreadablePdf(_) | PageImageError::UnusablePageSize { .. } => {
                    StatusCode::UNPROCESSABLE_ENTITY
                }
                PageImageError::Encode(_) => StatusCode::INTERNAL_SERVER_ERROR,
            };
            failed(status, err.into())
        })
}

/// What an image was drawn from. The time and length of the file are part of it, so a manual
/// that is replaced is drawn again.
#[derive(Debug, Clone, PartialEq)]
struct Key {
    path: PathBuf,
    modified: Option<SystemTime>,
    len: u64,
    page: usize,
    size: PageImageSize,
}

/// The images used last, up to `max_bytes` together. The one used longest ago is first.
struct Cache {
    images: VecDeque<(Key, Bytes)>,
    bytes: usize,
    max_bytes: usize,
}

impl Cache {
    fn new(max_bytes: usize) -> Cache {
        Cache {
            images: VecDeque::new(),
            bytes: 0,
            max_bytes,
        }
    }

    fn get(&mut self, key: &Key) -> Option<Bytes> {
        let at = self.images.iter().position(|(kept, _)| kept == key)?;
        let image = self.images.remove(at)?;
        let webp = image.1.clone();
        self.images.push_back(image);
        Some(webp)
    }

    fn insert(&mut self, key: Key, webp: Bytes) {
        if self.get(&key).is_some() {
            return; // two requests drew the same page at the same time
        }
        self.bytes += webp.len();
        self.images.push_back((key, webp));
        while self.bytes > self.max_bytes {
            let Some((_, dropped)) = self.images.pop_front() else {
                break;
            };
            self.bytes -= dropped.len();
        }
    }
}

// A panic while the cache was locked leaves nothing worse than a wrong size count.
fn lock(cache: &Mutex<Cache>) -> std::sync::MutexGuard<'_, Cache> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use axum::{body::Body, http::Request};
    use http_body_util::BodyExt;
    use rstest::rstest;
    use tempfile::TempDir;
    use tower::ServiceExt;

    use crate::pdf::gen_fixture_pdfs::{BOILER, PUMP, TestPdfs};

    use super::*;

    // A docs folder with manuals in it, a broken one, files that must never be read, and a PDF
    // next to the folder.
    struct Docs {
        root: TempDir,
        images: PageImages,
    }

    impl Docs {
        fn new() -> Docs {
            let root = TempDir::new().unwrap();
            let docs = root.path().join("docs");
            let pdfs = TestPdfs::generate();
            fs::create_dir_all(docs.join("pump manuals")).unwrap();
            fs::create_dir_all(docs.join("folder.pdf")).unwrap();
            fs::copy(pdfs.path(BOILER), docs.join("boiler.pdf")).unwrap();
            fs::copy(pdfs.path(PUMP), docs.join("pump manuals/p #1.pdf")).unwrap();
            fs::copy(pdfs.path(PUMP), docs.join("Upper.PDF")).unwrap();
            fs::copy(pdfs.path(BOILER), docs.join("notes.txt")).unwrap();
            fs::write(docs.join("broken.pdf"), "%PDF-broken").unwrap();
            fs::copy(pdfs.path(BOILER), root.path().join("outside.pdf")).unwrap();
            let images = PageImages {
                dir: docs,
                permits: Arc::new(Semaphore::new(2)),
                time_limit: TIME_LIMIT,
                cache: Arc::new(Mutex::new(Cache::new(MAX_CACHE_BYTES))),
            };
            Docs { root, images }
        }

        async fn get(&self, uri: &str) -> (StatusCode, Option<String>, Bytes) {
            let router: Router =
                Router::new().nest(PAGE_IMAGES_PREFIX, router_for(self.images.clone()));
            let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
            let response = router.oneshot(request).await.unwrap();
            let status = response.status();
            let content_type = response
                .headers()
                .get(header::CONTENT_TYPE)
                .map(|value| value.to_str().unwrap().to_owned());
            let body = response.into_body().collect().await.unwrap().to_bytes();
            (status, content_type, body)
        }
    }

    #[rstest]
    #[case::thumbnail("thumbnail", 300)]
    #[case::enlarged("enlarged", 1400)]
    #[tokio::test]
    async fn a_page_is_served_as_a_webp_in_both_sizes(#[case] size: &str, #[case] width: u32) {
        let uri = format!("/page-images/boiler.pdf?page=2&size={size}");
        let (status, content_type, body) = Docs::new().get(&uri).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type.as_deref(), Some("image/webp"));
        let image = image::load_from_memory_with_format(&body, image::ImageFormat::WebP).unwrap();
        assert_eq!(image.width(), width);
    }

    #[rstest]
    #[case::a_space_and_a_hash("/page-images/pump%20manuals/p%20%231.pdf")]
    #[case::the_extension_in_capitals("/page-images/Upper.PDF")]
    #[tokio::test]
    async fn the_names_that_docs_serves_work_here_too(#[case] path: &str) {
        let (status, _, _) = Docs::new()
            .get(&format!("{path}?page=1&size=thumbnail"))
            .await;
        assert_eq!(status, StatusCode::OK);
    }

    #[rstest]
    #[case::not_a_pdf("/page-images/notes.txt")]
    #[case::a_folder("/page-images/folder.pdf")]
    #[case::a_missing_pdf("/page-images/missing.pdf")]
    #[case::out_of_the_folder("/page-images/../outside.pdf")]
    #[case::out_of_the_folder_encoded("/page-images/%2e%2e/outside.pdf")]
    #[case::out_of_the_folder_with_an_encoded_slash("/page-images/..%2foutside.pdf")]
    #[case::out_of_a_subfolder("/page-images/pump%20manuals/../../outside.pdf")]
    #[case::a_null_byte("/page-images/boiler%00.pdf")]
    #[tokio::test]
    async fn nothing_else_is_drawn(#[case] path: &str) {
        let (status, _, body) = Docs::new()
            .get(&format!("{path}?page=1&size=thumbnail"))
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
        assert!(body.is_empty(), "{path}");
    }

    // A real PDF at an absolute path, so a 404 can only come from the path check.
    #[tokio::test]
    async fn an_absolute_path_is_refused() {
        let docs = Docs::new();
        let outside = docs.root.path().join("outside.pdf");
        assert!(outside.is_file());
        assert_eq!(pdf_in(&docs.images.dir, outside.to_str().unwrap()), None);

        let uri = format!(
            "/page-images/{}?page=1&size=thumbnail",
            outside.to_str().unwrap()
        );
        let (status, _, _) = docs.get(&uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[rstest]
    #[case::page_zero("boiler.pdf?page=0&size=thumbnail", StatusCode::NOT_FOUND)]
    #[case::after_the_last("boiler.pdf?page=3&size=thumbnail", StatusCode::NOT_FOUND)]
    #[case::a_broken_pdf("broken.pdf?page=1&size=thumbnail", StatusCode::UNPROCESSABLE_ENTITY)]
    #[case::no_page("boiler.pdf?size=thumbnail", StatusCode::BAD_REQUEST)]
    #[case::no_size("boiler.pdf?page=1", StatusCode::BAD_REQUEST)]
    #[case::a_negative_page("boiler.pdf?page=-1&size=thumbnail", StatusCode::BAD_REQUEST)]
    #[case::a_size_of_your_own("boiler.pdf?page=1&size=9999", StatusCode::BAD_REQUEST)]
    #[tokio::test]
    async fn a_page_that_cannot_be_drawn_says_why(
        #[case] rest: &str,
        #[case] expected: StatusCode,
    ) {
        let (status, _, _) = Docs::new().get(&format!("/page-images/{rest}")).await;
        assert_eq!(status, expected);
    }

    // With every permit taken nothing can be drawn, so an image that still comes was kept.
    #[tokio::test]
    async fn a_drawn_page_is_kept_and_a_new_one_waits_for_its_turn() {
        let mut docs = Docs::new();
        docs.images.time_limit = Duration::from_millis(200);
        let first = "/page-images/boiler.pdf?page=1&size=thumbnail";
        let drawn = {
            // Drawn without the short limit, which a slow machine could miss.
            let wanted = Wanted {
                page: 1,
                size: PageImageSize::Thumbnail,
            };
            docs.images
                .get(docs.images.dir.join("boiler.pdf"), wanted)
                .await
                .unwrap()
        };
        let _all = docs
            .images
            .permits
            .clone()
            .try_acquire_many_owned(2)
            .unwrap();

        let (status, _, body) = docs.get(first).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, drawn);

        let (status, _, _) = docs
            .get("/page-images/boiler.pdf?page=2&size=thumbnail")
            .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn the_permits_are_given_back() {
        let docs = Docs::new();
        for uri in [
            "/page-images/boiler.pdf?page=1&size=thumbnail",
            "/page-images/boiler.pdf?page=9&size=thumbnail",
            "/page-images/broken.pdf?page=1&size=thumbnail",
        ] {
            docs.get(uri).await;
        }
        // The thread lets go of its permit just after it sent the result.
        let _all =
            tokio::time::timeout(Duration::from_secs(5), docs.images.permits.acquire_many(2))
                .await
                .expect("every permit should come back")
                .unwrap();
    }

    #[tokio::test]
    async fn a_manual_that_is_replaced_is_drawn_again() {
        let docs = Docs::new();
        let uri = "/page-images/boiler.pdf?page=1&size=thumbnail";
        let (_, _, before) = docs.get(uri).await;
        let dir = &docs.images.dir;
        fs::copy(dir.join("Upper.PDF"), dir.join("boiler.pdf")).unwrap();

        let (status, _, after) = docs.get(uri).await;

        assert_eq!(status, StatusCode::OK);
        assert_ne!(before, after);
    }

    #[test]
    fn a_full_cache_drops_the_image_used_longest_ago() {
        let key = |page| Key {
            path: "boiler.pdf".into(),
            modified: None,
            len: 1,
            page,
            size: PageImageSize::Thumbnail,
        };
        let webp = Bytes::from_static(&[0; 10]);
        let mut cache = Cache::new(25);
        cache.insert(key(1), webp.clone());
        cache.insert(key(2), webp.clone());
        cache.insert(key(2), webp.clone()); // counted once
        assert!(cache.get(&key(1)).is_some()); // now page 2 was used longest ago

        cache.insert(key(3), webp);

        assert!(cache.get(&key(2)).is_none());
        assert!(cache.get(&key(1)).is_some() && cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, 20);

        cache.insert(key(4), Bytes::from_static(&[0; 26])); // larger than the whole cache
        assert_eq!((cache.images.len(), cache.bytes), (0, 0));
    }
}
