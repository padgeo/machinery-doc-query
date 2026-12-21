//! Adding manuals from the browser: `GET /upload` shows a file picker, `POST /upload` saves the
//! PDFs into `--docs-dir` and ingests them into the collection, then shows what happened.
//!
//! The page has no login, so this is careful about what it accepts: PDFs only (by name and by
//! their first bytes), saved under their bare file name so nothing lands outside the docs folder,
//! at most `MAX_UPLOAD_BYTES` in one upload, and one upload at a time. A file is only added to
//! the docs folder once it was ingested, so every file there can be found by a question.

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result};
use askama::Template;
use askama_web::WebTemplate;
use axum::{
    extract::{Multipart, State, multipart::MultipartRejection},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};

use super::AppState;

/// The most one upload may hold, all files together.
pub const MAX_UPLOAD_BYTES: usize = 100 * 1024 * 1024;

/// The name the form field holds the files under.
const FIELD: &str = "files";

/// The upload page. `enabled` is false without `--docs-dir`: the files need a folder to live
/// in, so the page says how to start the server instead of showing the picker.
#[derive(Template, WebTemplate)]
#[template(path = "upload.html")]
pub struct UploadPage {
    pub enabled: bool,
    pub result: Option<UploadView>,
}

/// Only the result, for htmx to put in `#upload-result`.
#[derive(Template, WebTemplate)]
#[template(path = "_upload.html")]
pub struct UploadFragment {
    pub result: UploadView,
}

/// What an upload ended with.
#[derive(Debug, PartialEq)]
pub enum UploadView {
    /// The files were ingested. Each list holds bare file names.
    Done {
        added: Vec<String>,
        no_text: Vec<String>,
        failed: Vec<(String, String)>,
    },
    /// Nothing was saved or ingested, and this says why.
    Refused { message: String },
    /// Ingesting failed (Qdrant or the embeddings), with what caused it.
    Failed {
        message: String,
        causes: Vec<String>,
    },
}

/// The name an uploaded file is saved as, from the name the browser sent: its last part only
/// (some browsers send a whole path), with a lowercase `.pdf` because ingest only looks for
/// that. A name that is not a PDF, is hidden (starts with `.`), or holds control characters is
/// refused with a message for the page.
pub fn saved_name(sent: &str) -> Result<String, String> {
    let name = sent.rsplit(['/', '\\']).next().unwrap_or("").trim();
    if name.chars().any(char::is_control) {
        return Err("A file name holds characters that cannot be saved.".to_owned());
    }
    let Some(stem) = name
        .len()
        .checked_sub(4)
        .filter(|&cut| name.is_char_boundary(cut) && name[cut..].eq_ignore_ascii_case(".pdf"))
        .map(|cut| name[..cut].trim_end())
    else {
        return Err(format!(
            "\"{name}\" is not a PDF. Only PDF files can be added."
        ));
    };
    if stem.is_empty() || stem.starts_with('.') {
        return Err(format!(
            "\"{name}\" is not a name a manual can be saved under."
        ));
    }
    Ok(format!("{stem}.pdf"))
}

pub async fn page(State(state): State<Arc<AppState>>) -> UploadPage {
    UploadPage {
        enabled: state.docs_dir.is_some(),
        result: None,
    }
}

/// Saves the uploaded PDFs and ingests them: see the module. htmx gets only the result, a
/// browser without JavaScript the whole page.
pub async fn upload(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    let (status, result) = upload_files(&state, multipart).await;
    if headers.contains_key("hx-request") {
        (status, UploadFragment { result }).into_response()
    } else {
        let page = UploadPage {
            enabled: state.docs_dir.is_some(),
            result: Some(result),
        };
        (status, page).into_response()
    }
}

fn refused(status: StatusCode, message: impl Into<String>) -> (StatusCode, UploadView) {
    (
        status,
        UploadView::Refused {
            message: message.into(),
        },
    )
}

async fn upload_files(
    state: &AppState,
    multipart: Result<Multipart, MultipartRejection>,
) -> (StatusCode, UploadView) {
    let Some(docs_dir) = &state.docs_dir else {
        return refused(
            StatusCode::CONFLICT,
            "Adding manuals needs a folder to keep them in: start the server with \
             --docs-dir <folder>, the folder you ingest from.",
        );
    };
    let Ok(_one_at_a_time) = state.upload_lock.try_lock() else {
        return refused(
            StatusCode::CONFLICT,
            "Another upload is being ingested. Try again when it has finished.",
        );
    };
    let files = match read_files(multipart).await {
        Ok(files) => files,
        Err(refusal) => return refusal,
    };

    let staging = match save_all(&files).await {
        Ok(staging) => staging,
        Err(err) => return failed(&err),
    };
    let summary = match state.app.ingest(staging.path()).await {
        Ok(summary) => summary,
        Err(err) => return failed(&err),
    };
    // Only what was ingested joins the docs folder: a scan without text would be a file that
    // no question can find.
    for path in &summary.succeeded {
        let name = bare_name(path);
        if let Err(err) = tokio::fs::copy(path, docs_dir.join(&name))
            .await
            .with_context(|| {
                format!("{name} was ingested, but could not be saved in the docs folder")
            })
        {
            return failed(&err);
        }
    }
    let result = UploadView::Done {
        added: summary
            .succeeded
            .iter()
            .map(|path| bare_name(path))
            .collect(),
        no_text: summary
            .skipped
            .iter()
            .map(|(path, _)| bare_name(path))
            .collect(),
        failed: summary
            .failed
            .iter()
            .map(|(path, why)| (bare_name(path), why.clone()))
            .collect(),
    };
    (StatusCode::OK, result)
}

/// The files of the form, checked, as (saved name, bytes). A refusal is the whole upload's:
/// nothing is saved when one file is wrong.
async fn read_files(
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Vec<(String, Vec<u8>)>, (StatusCode, UploadView)> {
    let mut multipart = multipart.map_err(|why| refused(why.status(), why.body_text()))?;
    let mut files = Vec::new();
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(why) => return Err(too_large_or(why)),
        };
        if field.name() != Some(FIELD) {
            continue;
        }
        // A form sent with no file chosen still holds one empty part, with no name.
        let sent = field.file_name().unwrap_or("").to_owned();
        if sent.is_empty() {
            continue;
        }
        let name = saved_name(&sent)
            .map_err(|message| refused(StatusCode::UNPROCESSABLE_ENTITY, message))?;
        let bytes = field.bytes().await.map_err(too_large_or)?;
        if !bytes.starts_with(b"%PDF-") {
            return Err(refused(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("\"{name}\" is not a PDF file, even though its name ends in .pdf."),
            ));
        }
        files.push((name, bytes.to_vec()));
    }
    if files.is_empty() {
        return Err(refused(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Choose one or more PDF files first.",
        ));
    }
    Ok(files)
}

fn too_large_or(why: axum::extract::multipart::MultipartError) -> (StatusCode, UploadView) {
    if why.status() == StatusCode::PAYLOAD_TOO_LARGE {
        refused(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "The files are too large: one upload can hold {} MB at most. Add them in smaller groups.",
                MAX_UPLOAD_BYTES / (1024 * 1024)
            ),
        )
    } else {
        refused(why.status(), why.body_text())
    }
}

/// A folder of its own with the files in it, removed when it is dropped. Ingesting this folder
/// stores each file under its bare name, the name it gets in the docs folder.
async fn save_all(files: &[(String, Vec<u8>)]) -> Result<tempfile::TempDir> {
    let staging = tempfile::Builder::new()
        .prefix("machinery-doc-query-upload-")
        .tempdir()
        .context("Could not make a folder for the upload")?;
    for (name, bytes) in files {
        tokio::fs::write(staging.path().join(name), bytes)
            .await
            .with_context(|| format!("Could not save {name}"))?;
    }
    Ok(staging)
}

fn failed(err: &anyhow::Error) -> (StatusCode, UploadView) {
    tracing::error!("Could not add the uploaded manuals: {err:#}");
    let mut chain = err.chain().map(ToString::to_string);
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        UploadView::Failed {
            message: chain.next().unwrap_or_default(),
            causes: chain.collect(),
        },
    )
}

fn bare_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::plain("boiler.pdf", "boiler.pdf")]
    #[case::capital_extension("Boiler X200.PDF", "Boiler X200.pdf")]
    #[case::unix_path("manuals/pumps/pump.pdf", "pump.pdf")]
    #[case::windows_path(r"C:\Users\me\pump.pdf", "pump.pdf")]
    #[case::climbing_out("../../etc/evil.pdf", "evil.pdf")]
    #[case::climbing_out_windows(r"..\..\evil.pdf", "evil.pdf")]
    #[case::spaces_around("  pump .pdf ", "pump.pdf")]
    #[case::unicode("Kessel Übersicht.pdf", "Kessel Übersicht.pdf")]
    fn a_pdf_is_saved_under_its_bare_name(#[case] sent: &str, #[case] saved: &str) {
        assert_eq!(saved_name(sent), Ok(saved.to_owned()));
    }

    #[rstest]
    #[case::no_extension("boiler")]
    #[case::other_extension("notes.txt")]
    #[case::pdf_inside_the_name("boiler.pdf.exe")]
    #[case::only_the_extension(".pdf")]
    #[case::hidden(".env.pdf")]
    #[case::folder_only("manuals/")]
    #[case::climbing_folder("../")]
    #[case::empty("")]
    #[case::control_character("boil\ner.pdf")]
    #[case::multi_byte_before_the_cut("ü.pd")]
    fn anything_else_is_refused(#[case] sent: &str) {
        assert!(saved_name(sent).is_err(), "{sent:?} was accepted");
    }

    #[test]
    fn the_refusal_names_the_file() {
        let message = saved_name("dir/notes.txt").unwrap_err();
        assert!(message.contains("\"notes.txt\""), "{message}");
    }
}
