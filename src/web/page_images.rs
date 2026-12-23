//! Pages of the manuals as images: `/page-images/<file>?page=<page>&size=thumbnail`, or
//! `size=enlarged`. With `figure=<number>` instead of a size, only that figure of the page. Like `/docs`, this is only there with `serve --docs-dir <folder>`, and it
//! only reads PDFs inside that folder.
//!
//! Drawing a page takes far more work than sending a file, and a damaged PDF can take very long,
//! so only a few pages are drawn at once, a request gives up after a while, and the images drawn
//! last are kept in memory. Finding out which pages have a drawing, for the thumbnails in an
//! answer, reads the same files and is limited the same way.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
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
use tokio::{
    sync::{OwnedSemaphorePermit, Semaphore, oneshot},
    task::JoinSet,
};

use super::{docs::url_path, step_figures::DrawnSources};
use crate::{
    answer::Source,
    pdf::{
        drawings::{DrawnPage, pages_with_drawings},
        figures::ManualStep,
        page_image::{PageImageError, PageImageSize, figure_as_webp, page_as_webp},
    },
};

/// Where the page images are served.
pub const PAGE_IMAGES_PREFIX: &str = "/page-images";

/// How many pages are drawn at once, on a machine with at least as many cores.
const MAX_DRAWING: usize = 4;

/// How long a request waits for its image, the wait for its turn included.
const TIME_LIMIT: Duration = Duration::from_secs(20);

/// How long an answer waits to learn which of its pages have a drawing. After that it is shown
/// without the thumbnails that are not known yet.
const CHECK_TIME_LIMIT: Duration = Duration::from_secs(3);

/// How much memory the kept images may take: about 100 large ones.
const MAX_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// The link to the image of `page` of `file`, for a `source_file` as ingest stores it. `None`
/// when the path cannot be a file inside the folder, as for `doc_href`.
pub fn page_image_href(file: &Path, page: usize, size: PageImageSize) -> Option<String> {
    let size = match size {
        PageImageSize::Thumbnail => "thumbnail",
        PageImageSize::Enlarged => "enlarged",
    };
    let path = url_path(PAGE_IMAGES_PREFIX, file)?;
    Some(format!("{path}?page={page}&size={size}"))
}

/// The link to the image of one figure of `page`, like `page_image_href`.
pub fn figure_href(file: &Path, page: usize, figure: usize) -> Option<String> {
    let path = url_path(PAGE_IMAGES_PREFIX, file)?;
    Some(format!("{path}?page={page}&figure={figure}"))
}

/// The routes under `/page-images`.
pub fn page_images_router<S: Clone + Send + Sync + 'static>(images: PageImages) -> Router<S> {
    Router::new()
        .route("/{*file}", get(page_image))
        .with_state(images)
}

/// Draws and checks the pages of the PDFs in `dir`. A clone shares the limits and the cache.
#[derive(Clone)]
pub struct PageImages {
    dir: PathBuf,
    permits: Arc<Semaphore>,
    time_limit: Duration,
    check_time_limit: Duration,
    cache: Arc<Mutex<Cache>>,
}

/// What a link asks for: either a size or a figure.
#[derive(Debug, Clone, Copy, Deserialize)]
struct Asked {
    page: usize,
    size: Option<PageImageSize>,
    figure: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Wanted {
    page: usize,
    part: Part,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    WholePage(PageImageSize),
    Figure(usize),
}

async fn page_image(
    State(images): State<PageImages>,
    UrlPath(file): UrlPath<String>,
    Query(asked): Query<Asked>,
) -> Response {
    let part = match (asked.size, asked.figure) {
        (Some(size), None) => Part::WholePage(size),
        (None, Some(figure)) => Part::Figure(figure),
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };
    let wanted = Wanted {
        page: asked.page,
        part,
    };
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
    pub fn new(dir: &Path) -> PageImages {
        let cores = thread::available_parallelism().map_or(1, |cores| cores.get());
        PageImages {
            dir: dir.to_owned(),
            permits: Arc::new(Semaphore::new(cores.min(MAX_DRAWING))),
            time_limit: TIME_LIMIT,
            check_time_limit: CHECK_TIME_LIMIT,
            cache: Arc::new(Mutex::new(Cache::new(MAX_CACHE_BYTES))),
        }
    }

    /// Which of `sources` cite a page with a drawing, by their number: from 1, as the steps
    /// cite them. With the numbered steps on those pages, to find the figure of a step. A file that is missing, broken or too slow to check has none, so this never
    /// keeps an answer from being shown.
    pub async fn with_drawings(&self, sources: &[Source]) -> DrawnSources {
        // Each file is read once, however many of its pages are cited.
        let mut cited: BTreeMap<PathBuf, Vec<usize>> = BTreeMap::new();
        let path_of = |source: &Source| pdf_in(&self.dir, source.file.to_str()?);
        for source in sources {
            if let Some(path) = path_of(source) {
                cited.entry(path).or_default().push(source.page);
            }
        }
        let mut checks = JoinSet::new();
        for (path, pages) in cited {
            let images = self.clone();
            checks.spawn(async move {
                let check = images.check(path.clone(), pages);
                match tokio::time::timeout(images.check_time_limit, check).await {
                    Ok(pages) => pages
                        .into_iter()
                        .map(|page| ((path.clone(), page.number), page.steps))
                        .collect(),
                    Err(_) => {
                        tracing::warn!("Gave up looking for drawings in {}", path.display());
                        Vec::new()
                    }
                }
            });
        }
        let drawings: HashMap<(PathBuf, usize), Vec<ManualStep>> =
            checks.join_all().await.into_iter().flatten().collect();
        (1..)
            .zip(sources)
            .filter_map(|(number, source)| {
                let steps = drawings.get(&(path_of(source)?, source.page))?;
                Some((number, steps.clone()))
            })
            .collect()
    }

    async fn check(&self, path: PathBuf, pages: Vec<usize>) -> Vec<DrawnPage> {
        let Ok(permit) = self.permits.clone().acquire_owned().await else {
            return Vec::new();
        };
        let checked = on_own_thread(permit, move || {
            let found = std::fs::read(&path)
                .map_err(anyhow::Error::from)
                .and_then(|pdf| Ok(pages_with_drawings(pdf, &pages)?));
            found.unwrap_or_else(|err| {
                tracing::warn!("Could not look for drawings in {}: {err:#}", path.display());
                Vec::new()
            })
        });
        checked.await.unwrap_or_default()
    }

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
            wanted,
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

        let cache = self.cache.clone();
        let drawn = on_own_thread(permit, move || {
            let result = draw(&key);
            // Kept even when the request gave up, for when it is asked again.
            if let Ok(webp) = &result {
                lock(&cache).insert(key, webp.clone());
            }
            result
        });
        drawn
            .await
            .unwrap_or(Err(StatusCode::INTERNAL_SERVER_ERROR))
    }
}

/// Runs `work` on a thread of its own. `None` when it panicked, which is printed already, or
/// when there is no thread to be had.
///
/// Not `spawn_blocking`: the server waits for those when it stops, so a PDF that never finishes
/// would keep Ctrl-C from working. The permit goes along, so work that goes on after its
/// request gave up keeps counting towards the limit.
async fn on_own_thread<T: Send + 'static>(
    permit: OwnedSemaphorePermit,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let (sender, done) = oneshot::channel();
    thread::Builder::new()
        .name("page-image".to_owned())
        .spawn(move || {
            let _permit = permit;
            // Nobody listens any more when the request gave up.
            let _ = sender.send(work());
        })
        .inspect_err(|err| tracing::error!("Could not start a thread for a page: {err}"))
        .ok()?;
    done.await.ok()
}

fn draw(key: &Key) -> Result<Bytes, StatusCode> {
    let failed = |status, err: anyhow::Error| {
        tracing::warn!(
            "Could not draw page {} of {}: {err:#}",
            key.wanted.page,
            key.path.display()
        );
        status
    };
    let pdf = std::fs::read(&key.path)
        .map_err(|err| failed(StatusCode::INTERNAL_SERVER_ERROR, err.into()))?;
    let Wanted { page, part } = key.wanted;
    let drawn = match part {
        Part::WholePage(size) => page_as_webp(pdf, page, size),
        Part::Figure(figure) => figure_as_webp(pdf, page, figure),
    };
    drawn.map(Bytes::from).map_err(|err| {
        let status = match err {
            PageImageError::NoSuchPage(_) | PageImageError::NoSuchFigure { .. } => {
                StatusCode::NOT_FOUND
            }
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
    wanted: Wanted,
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

    use crate::pdf::gen_fixture_pdfs::{BOILER, PUMP, TestPdfs, curves, pdf_with_pages, text};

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
                check_time_limit: CHECK_TIME_LIMIT,
                cache: Arc::new(Mutex::new(Cache::new(MAX_CACHE_BYTES))),
            };
            Docs { root, images }
        }

        async fn get(&self, uri: &str) -> (StatusCode, Option<String>, Bytes) {
            let router: Router =
                Router::new().nest(PAGE_IMAGES_PREFIX, page_images_router(self.images.clone()));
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
    #[case::a_figure_it_does_not_have("boiler.pdf?page=1&figure=1", StatusCode::NOT_FOUND)]
    #[case::figure_zero("boiler.pdf?page=1&figure=0", StatusCode::NOT_FOUND)]
    #[case::a_figure_and_a_size(
        "boiler.pdf?page=1&figure=1&size=thumbnail",
        StatusCode::BAD_REQUEST
    )]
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
                part: Part::WholePage(PageImageSize::Thumbnail),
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

    // ---- the thumbnails of an answer ----

    fn source(file: &str, page: usize) -> Source {
        Source {
            file: PathBuf::from(file),
            page,
        }
    }

    // Page 1 of `drawn.pdf` has a drawing and page 2 has none.
    fn docs_with_a_drawing() -> Docs {
        let docs = Docs::new();
        let pdf = pdf_with_pages(&[&curves(60, 100.0, 100.0, 80.0), ""]);
        fs::write(docs.images.dir.join("drawn.pdf"), &pdf).unwrap();
        fs::write(docs.root.path().join("drawn-outside.pdf"), pdf).unwrap();
        docs
    }

    #[tokio::test]
    async fn sources_with_a_drawing_are_named_by_their_number() {
        let docs = docs_with_a_drawing();
        let sources = [
            source("boiler.pdf", 1),
            source("drawn.pdf", 2),
            source("drawn.pdf", 1),
            source("broken.pdf", 1),
            source("missing.pdf", 1),
            source("../drawn-outside.pdf", 1),
            source("drawn.pdf", 9),
        ];
        assert_eq!(
            docs.images.with_drawings(&sources).await,
            HashMap::from([(3, vec![])])
        );
        assert!(docs.images.with_drawings(&[]).await.is_empty());
    }

    #[tokio::test]
    async fn an_answer_does_not_wait_long_for_its_thumbnails() {
        let mut docs = docs_with_a_drawing();
        docs.images.check_time_limit = Duration::from_millis(50);
        let _all = docs
            .images
            .permits
            .clone()
            .try_acquire_many_owned(2)
            .unwrap();

        let sources = [source("drawn.pdf", 1)];
        let found = docs.images.with_drawings(&sources);

        let found = tokio::time::timeout(Duration::from_secs(5), found)
            .await
            .expect("should give up by itself");
        assert!(found.is_empty());
    }

    #[tokio::test]
    async fn a_panic_on_the_thread_is_no_result_and_gives_the_permit_back() {
        let permits = Arc::new(Semaphore::new(1));
        let permit = permits.clone().acquire_owned().await.unwrap();
        let result: Option<()> = on_own_thread(permit, || panic!("the renderer blew up")).await;
        assert_eq!(result, None);
        let _back = tokio::time::timeout(Duration::from_secs(5), permits.acquire())
            .await
            .expect("the permit should come back")
            .unwrap();
    }

    // The link page_image_href makes is the one that is served.
    #[tokio::test]
    async fn the_links_to_the_images_are_served() {
        for size in [PageImageSize::Thumbnail, PageImageSize::Enlarged] {
            let href = page_image_href(Path::new("pump manuals/p #1.pdf"), 1, size).unwrap();
            let (status, _, _) = Docs::new().get(&href).await;
            assert_eq!(status, StatusCode::OK, "{href}");
        }
        let outside = page_image_href(Path::new("../a.pdf"), 1, PageImageSize::Thumbnail);
        assert_eq!(outside, None);
    }

    // Page 1 has a step with a figure under it.
    #[tokio::test]
    async fn a_figure_is_found_with_its_step_and_served() {
        let docs = Docs::new();
        let page = text(50.0, 500.0, "1. Open the valve.") + &curves(60, 100.0, 380.0, 100.0);
        fs::write(docs.images.dir.join("figure.pdf"), pdf_with_pages(&[&page])).unwrap();

        let found = docs.images.with_drawings(&[source("figure.pdf", 1)]).await;
        let step = ManualStep {
            text: "Open the valve.".to_owned(),
            figure: Some(1),
        };
        assert_eq!(found, HashMap::from([(1, vec![step])]));

        let href = figure_href(Path::new("figure.pdf"), 1, 1).unwrap();
        let (status, content_type, _) = docs.get(&href).await;
        assert_eq!(status, StatusCode::OK, "{href}");
        assert_eq!(content_type.as_deref(), Some("image/webp"));
    }

    #[test]
    fn a_full_cache_drops_the_image_used_longest_ago() {
        let key = |page| Key {
            path: "boiler.pdf".into(),
            modified: None,
            len: 1,
            wanted: Wanted {
                page,
                part: Part::WholePage(PageImageSize::Thumbnail),
            },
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
