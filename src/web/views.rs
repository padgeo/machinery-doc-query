//! What the pages show, made from the results of `App`. The text is prepared here, in Rust, so
//! the templates only lay it out and the tests can check it without a browser.
//!
//! Model output and PDF text are untrusted: askama escapes everything it prints, and nothing
//! here or in the templates may turn that off (no `|safe`).

use std::collections::HashSet;

use askama::Template;
use askama_web::WebTemplate;

use super::{
    docs::doc_href,
    page_images::{figure_href, page_image_href},
    step_figures::{DrawnSources, FigureOfStep, figures_of_steps},
};
use crate::{
    answer::{Answer, AnswerStep, Source},
    app::Asked,
    chunk::RetrievedChunk,
    doctor::{Check, Report, Status},
    pdf::page_image::PageImageSize,
};

/// The ask page. `answer` is shown under the form when the form was sent without JavaScript;
/// with htmx only `AnswerFragment` is sent and put in place.
#[derive(Template, WebTemplate)]
#[template(path = "ask.html")]
pub struct AskPage {
    pub question: String,
    pub retrieval_only: bool,
    pub answer: Option<AnswerView>,
}

impl AskPage {
    pub fn empty() -> AskPage {
        AskPage {
            question: String::new(),
            retrieval_only: false,
            answer: None,
        }
    }
}

/// Only the answer, for htmx to put in `#answer`.
#[derive(Template, WebTemplate)]
#[template(path = "_answer.html")]
pub struct AnswerFragment {
    pub view: AnswerView,
}

/// Everything the answer area can show.
#[derive(Debug, PartialEq)]
pub enum AnswerView {
    /// A procedure: the summary, the steps with their warnings and citations, and the sources.
    Steps {
        summary: String,
        steps: Vec<StepView>,
        sources: Vec<SourceView>,
    },
    /// The model said it cannot answer, and why.
    Unable { reason: String },
    /// The passages that were found, best first, and why there is no answer when it was not
    /// the passages that were asked for.
    Passages {
        passages: Vec<PassageView>,
        note: Option<&'static str>,
    },
    /// Something is wrong with the form, such as an empty question. Nothing was asked.
    FormProblem { message: String },
    /// Asking failed: the error and what caused it, the way the CLI prints them.
    Failed {
        message: String,
        causes: Vec<String>,
    },
    /// Asking took longer than the server allows, `--web-timeout-secs`, and was stopped.
    TooSlow { seconds: u64 },
}

#[derive(Debug, PartialEq)]
pub struct StepView {
    pub instruction: String,
    pub warnings: Vec<String>,
    /// `[1, 2]`, or `[no source]` when the step cites nothing, as in the CLI.
    pub citations: String,
    /// The figure of this step, or the cited pages with a drawing, when the PDFs are served.
    pub drawings: Vec<DrawingView>,
}

/// A cited page, or only the figure on it, shown as a small image. It opens the whole page.
#[derive(Debug, PartialEq)]
pub struct DrawingView {
    pub file: String,
    pub page: usize,
    /// The link to the small image.
    pub image: String,
    pub enlarged: String,
}

#[derive(Debug, PartialEq)]
pub struct SourceView {
    pub number: usize,
    pub file: String,
    pub page: usize,
    /// The link that opens the PDF at the page, when the PDFs are served (`--docs-dir`).
    pub href: Option<String>,
}

#[derive(Debug, PartialEq)]
pub struct PassageView {
    /// `manual.pdf, page 3, score 0.87`, as in the CLI.
    pub heading: String,
    pub text: String,
    /// The link that opens the PDF at the page, when the PDFs are served (`--docs-dir`).
    pub href: Option<String>,
}

impl AnswerView {
    /// `link`: whether the PDFs are served, so that the sources and passages can link to them.
    /// `drawn`: the sources whose page has a drawing. A step is shown with its own figure when
    /// that is clear. The pages without such a step are shown whole, under the first step that
    /// cites them. Nothing is shown twice: steps in a row often cite the same page.
    pub fn from_asked(asked: Asked, link: bool, drawn: &DrawnSources) -> AnswerView {
        match asked {
            Asked::Answer(Answer::Unable { reason }) => AnswerView::Unable {
                reason: reason.trim().to_owned(),
            },
            Asked::Answer(Answer::Steps {
                summary,
                steps,
                sources,
            }) => {
                let figures = figures_of_steps(&steps, &sources, drawn);
                let mut pages: HashSet<usize> = drawn.keys().copied().collect();
                for found in figures.iter().flatten() {
                    pages.remove(&found.source);
                }
                let mut shown = HashSet::new();
                AnswerView::Steps {
                    summary: summary.trim().to_owned(),
                    steps: steps
                        .iter()
                        .zip(figures)
                        .map(|(step, figure)| {
                            let figure = figure.filter(|figure| shown.insert(*figure));
                            step_view(step, figure, &sources, &mut pages)
                        })
                        .collect(),
                    sources: sources
                        .iter()
                        .zip(1..)
                        .map(|(source, number)| source_view(source, number, link))
                        .collect(),
                }
            }
            Asked::Passages { chunks, note } => AnswerView::Passages {
                passages: chunks
                    .iter()
                    .map(|found| passage_view(found, link))
                    .collect(),
                note,
            },
        }
    }

    /// The error and each cause under it, as anyhow's `{:?}` lists them after "Caused by".
    pub fn from_error(err: &anyhow::Error) -> AnswerView {
        let mut chain = err.chain().map(ToString::to_string);
        AnswerView::Failed {
            message: chain.next().unwrap_or_default(),
            causes: chain.collect(),
        }
    }
}

/// `pages`: the sources to show whole that no step has shown yet. The ones this step cites are
/// taken out.
fn step_view(
    step: &AnswerStep,
    figure: Option<FigureOfStep>,
    sources: &[Source],
    pages: &mut HashSet<usize>,
) -> StepView {
    let source = |number: usize| sources.get(number.checked_sub(1)?);
    let citations = if step.sources.is_empty() {
        "[no source]".to_owned()
    } else {
        let numbers: Vec<String> = step.sources.iter().map(usize::to_string).collect();
        format!("[{}]", numbers.join(", "))
    };
    StepView {
        instruction: step.instruction.trim().to_owned(),
        warnings: step
            .warnings
            .iter()
            .map(|warning| warning.trim().to_owned())
            .filter(|warning| !warning.is_empty())
            .collect(),
        citations,
        drawings: figure
            .and_then(|found| drawing_view(source(found.source)?, Some(found.figure)))
            .into_iter()
            .chain(
                step.sources
                    .iter()
                    .filter(|number| pages.remove(number))
                    .filter_map(|number| drawing_view(source(*number)?, None)),
            )
            .collect(),
    }
}

/// `figure`: the number of the figure to show instead of the whole page.
fn drawing_view(source: &Source, figure: Option<usize>) -> Option<DrawingView> {
    let Source { file, page } = source;
    let image = match figure {
        Some(figure) => figure_href(file, *page, figure),
        None => page_image_href(file, *page, PageImageSize::Thumbnail),
    };
    Some(DrawingView {
        file: file.display().to_string(),
        page: *page,
        image: image?,
        enlarged: page_image_href(file, *page, PageImageSize::Enlarged)?,
    })
}

fn source_view(source: &Source, number: usize, link: bool) -> SourceView {
    SourceView {
        number,
        file: source.file.display().to_string(),
        page: source.page,
        href: link.then(|| doc_href(&source.file, source.page)).flatten(),
    }
}

fn passage_view(found: &RetrievedChunk, link: bool) -> PassageView {
    let chunk = &found.chunk;
    PassageView {
        heading: format!(
            "{}, page {}, score {:.2}",
            found.chunk.source_file.display(),
            found.chunk.page_number,
            found.score
        ),
        text: chunk.text.trim().to_owned(),
        href: link
            .then(|| doc_href(&chunk.source_file, chunk.page_number))
            .flatten(),
    }
}

/// The status page. `report` is shown when the checks were run without JavaScript; with htmx
/// only `ReportFragment` is sent. Loading the page runs nothing: the checks send real requests
/// to Azure, which cost tokens and can take seconds.
#[derive(Template, WebTemplate)]
#[template(path = "status.html")]
pub struct StatusPage {
    pub report: Option<ReportView>,
}

/// Only the report, for htmx to put in `#report`.
#[derive(Template, WebTemplate)]
#[template(path = "_report.html")]
pub struct ReportFragment {
    pub report: ReportView,
}

/// What `doctor` found, one row per check in the order they ran, and the summary line.
#[derive(Debug, PartialEq)]
pub struct ReportView {
    pub checks: Vec<CheckView>,
    pub summary: String,
    /// Whether a check failed, to show the summary as an error.
    pub failed: bool,
}

#[derive(Debug, PartialEq)]
pub struct CheckView {
    pub name: &'static str,
    /// The CSS class of the badge: `ok`, `warn`, `fail` or `skip`.
    pub class: &'static str,
    /// The text of the badge.
    pub label: &'static str,
    pub message: String,
    pub hint: Option<String>,
}

impl ReportView {
    pub fn from_report(report: &Report) -> ReportView {
        ReportView {
            checks: report.checks.iter().map(check_view).collect(),
            summary: report.summary(),
            failed: report.failed() > 0,
        }
    }
}

fn check_view(check: &Check) -> CheckView {
    let (class, label) = match check.status {
        Status::Ok => ("ok", "OK"),
        Status::Warn => ("warn", "Warning"),
        Status::Fail => ("fail", "Failed"),
        Status::Skipped => ("skip", "Skipped"),
    };
    CheckView {
        name: check.name,
        class,
        label,
        message: check.message.clone(),
        hint: check.hint.clone(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{app::HASH_NO_CHAT_NOTE, chunk::Chunk, pdf::figures::ManualStep};

    fn found(file: &str, page: usize, text: &str, score: f32) -> RetrievedChunk {
        RetrievedChunk {
            chunk: Chunk {
                source_file: PathBuf::from(file),
                page_number: page,
                chunk_index: 0,
                text: text.to_owned(),
            },
            score,
        }
    }

    fn drain() -> Answer {
        Answer::Steps {
            summary: "  Drain the boiler.\n".to_owned(),
            steps: vec![
                AnswerStep {
                    instruction: "Open the drain valve.".to_owned(),
                    warnings: vec!["WARNING: scalding water.".to_owned(), "  ".to_owned()],
                    sources: vec![1, 2],
                },
                AnswerStep {
                    instruction: "Tighten the bolts.".to_owned(),
                    warnings: vec![],
                    sources: vec![],
                },
            ],
            sources: vec![
                Source {
                    file: PathBuf::from("boiler.pdf"),
                    page: 3,
                },
                Source {
                    file: PathBuf::from("manuals/pump 2.pdf"),
                    page: 7,
                },
            ],
        }
    }

    // The view when the PDFs are not served: no links.
    fn unlinked(asked: Asked) -> AnswerView {
        AnswerView::from_asked(asked, false, &DrawnSources::new())
    }

    fn fragment(view: AnswerView) -> String {
        AnswerFragment { view }.render().unwrap()
    }

    // ---- the view ----

    #[test]
    fn a_procedure_keeps_its_steps_warnings_citations_and_numbered_sources() {
        let view = unlinked(Asked::Answer(drain()));

        assert_eq!(
            view,
            AnswerView::Steps {
                summary: "Drain the boiler.".to_owned(),
                steps: vec![
                    StepView {
                        instruction: "Open the drain valve.".to_owned(),
                        warnings: vec!["WARNING: scalding water.".to_owned()],
                        citations: "[1, 2]".to_owned(),
                        drawings: vec![],
                    },
                    StepView {
                        instruction: "Tighten the bolts.".to_owned(),
                        warnings: vec![],
                        citations: "[no source]".to_owned(),
                        drawings: vec![],
                    },
                ],
                sources: vec![
                    SourceView {
                        number: 1,
                        file: "boiler.pdf".to_owned(),
                        page: 3,
                        href: None,
                    },
                    SourceView {
                        number: 2,
                        file: "manuals/pump 2.pdf".to_owned(),
                        page: 7,
                        href: None,
                    },
                ],
            }
        );
    }

    #[test]
    fn unable_keeps_the_reason() {
        let view = unlinked(Asked::Answer(Answer::Unable {
            reason: " The passages do not cover the pump.\n".to_owned(),
        }));
        assert_eq!(
            view,
            AnswerView::Unable {
                reason: "The passages do not cover the pump.".to_owned()
            }
        );
    }

    #[test]
    fn passages_keep_their_order_and_get_the_cli_heading() {
        let view = unlinked(Asked::Passages {
            chunks: vec![
                found("boiler.pdf", 3, "\nOpen the valve.\n", 0.876),
                found("pump.pdf", 1, "Prime the pump.", 0.5),
            ],
            note: Some(HASH_NO_CHAT_NOTE),
        });
        assert_eq!(
            view,
            AnswerView::Passages {
                passages: vec![
                    PassageView {
                        heading: "boiler.pdf, page 3, score 0.88".to_owned(),
                        text: "Open the valve.".to_owned(),
                        href: None,
                    },
                    PassageView {
                        heading: "pump.pdf, page 1, score 0.50".to_owned(),
                        text: "Prime the pump.".to_owned(),
                        href: None,
                    },
                ],
                note: Some(HASH_NO_CHAT_NOTE),
            }
        );
    }

    #[test]
    fn an_error_lists_its_causes_in_order() {
        let err = anyhow::anyhow!("connection refused")
            .context("Cannot reach Qdrant at http://localhost:6334")
            .context("Query failed");
        assert_eq!(
            AnswerView::from_error(&err),
            AnswerView::Failed {
                message: "Query failed".to_owned(),
                causes: vec![
                    "Cannot reach Qdrant at http://localhost:6334".to_owned(),
                    "connection refused".to_owned(),
                ],
            }
        );
    }

    // With the PDFs served, every source and passage links to its page.
    #[test]
    fn with_the_pdfs_served_sources_and_passages_get_links() {
        let AnswerView::Steps { sources, .. } =
            AnswerView::from_asked(Asked::Answer(drain()), true, &DrawnSources::new())
        else {
            panic!("expected the steps");
        };
        let hrefs: Vec<_> = sources
            .iter()
            .map(|source| source.href.as_deref())
            .collect();
        assert_eq!(
            hrefs,
            [
                Some("/docs/boiler.pdf#page=3"),
                Some("/docs/manuals/pump%202.pdf#page=7")
            ]
        );

        let passages = AnswerView::from_asked(
            Asked::Passages {
                chunks: vec![found("pump manual.pdf", 4, "Prime it.", 0.5)],
                note: None,
            },
            true,
            &DrawnSources::new(),
        );
        let AnswerView::Passages { passages, .. } = passages else {
            panic!("expected the passages");
        };
        assert_eq!(
            passages[0].href.as_deref(),
            Some("/docs/pump%20manual.pdf#page=4")
        );
    }

    // A path that cannot be in the folder stays text, even with the PDFs served.
    #[test]
    fn a_source_outside_the_folder_gets_no_link() {
        let answer = Answer::Steps {
            summary: String::new(),
            steps: vec![],
            sources: vec![Source {
                file: PathBuf::from("../secrets.pdf"),
                page: 1,
            }],
        };
        let AnswerView::Steps { sources, .. } =
            AnswerView::from_asked(Asked::Answer(answer), true, &DrawnSources::new())
        else {
            panic!("expected the steps");
        };
        assert_eq!(sources[0].href, None);
    }

    // ---- the fragment ----

    #[test]
    fn a_linked_source_opens_in_a_new_tab() {
        let html = fragment(AnswerView::from_asked(
            Asked::Answer(drain()),
            true,
            &DrawnSources::new(),
        ));
        assert!(
            html.contains(
                r#"[1] <a href="/docs/boiler.pdf#page=3" target="_blank" rel="noopener">boiler.pdf, page 3</a>"#
            ),
            "got: {html}"
        );

        let html = fragment(AnswerView::from_asked(
            Asked::Passages {
                chunks: vec![found("boiler.pdf", 3, "Open the valve.", 0.9)],
                note: None,
            },
            true,
            &DrawnSources::new(),
        ));
        assert!(
            html.contains(r#"<a href="/docs/boiler.pdf#page=3" target="_blank" rel="noopener">boiler.pdf, page 3, score 0.90</a>"#),
            "got: {html}"
        );
    }

    // Three steps: the first cites both sources, the second the first again, the last none.
    fn steps_with_drawings(drawings: &[usize]) -> AnswerView {
        let Answer::Steps {
            summary,
            mut steps,
            sources,
        } = drain()
        else {
            panic!("expected the steps");
        };
        steps.insert(
            1,
            AnswerStep {
                instruction: "Let it run.".to_owned(),
                warnings: vec![],
                sources: vec![1],
            },
        );
        let answer = Answer::Steps {
            summary,
            steps,
            sources,
        };
        let drawings = drawings.iter().map(|number| (*number, vec![])).collect();
        AnswerView::from_asked(Asked::Answer(answer), true, &drawings)
    }

    #[test]
    fn a_page_with_a_drawing_is_shown_once_under_the_first_step_that_cites_it() {
        let AnswerView::Steps { steps, .. } = steps_with_drawings(&[1, 2]) else {
            panic!("expected the steps");
        };
        assert_eq!(
            steps[0].drawings,
            [
                DrawingView {
                    file: "boiler.pdf".to_owned(),
                    page: 3,
                    image: "/page-images/boiler.pdf?page=3&size=thumbnail".to_owned(),
                    enlarged: "/page-images/boiler.pdf?page=3&size=enlarged".to_owned(),
                },
                DrawingView {
                    file: "manuals/pump 2.pdf".to_owned(),
                    page: 7,
                    image: "/page-images/manuals/pump%202.pdf?page=7&size=thumbnail".to_owned(),
                    enlarged: "/page-images/manuals/pump%202.pdf?page=7&size=enlarged".to_owned(),
                },
            ]
        );
        assert!(steps[1].drawings.is_empty() && steps[2].drawings.is_empty());
    }

    // Source 1 is cited by the first two steps, source 2 by the first.
    #[test]
    fn a_step_shows_its_figure_instead_of_the_page() {
        let answer = Answer::Steps {
            summary: String::new(),
            steps: [
                ("Get the tools.", vec![1, 2]),
                ("Open the drain valve.", vec![1]),
                ("Open the drain valve again.", vec![1]),
            ]
            .map(|(instruction, sources)| AnswerStep {
                instruction: instruction.to_owned(),
                warnings: vec![],
                sources,
            })
            .to_vec(),
            sources: [3, 4]
                .map(|page| Source {
                    file: "boiler.pdf".into(),
                    page,
                })
                .to_vec(),
        };
        let valve = ManualStep {
            text: "Open the drain valve.".to_owned(),
            figure: Some(2),
        };
        let drawn = DrawnSources::from([(1, vec![valve]), (2, vec![])]);

        let AnswerView::Steps { steps, .. } =
            AnswerView::from_asked(Asked::Answer(answer), true, &drawn)
        else {
            panic!("expected the steps");
        };

        let images = steps.iter().map(|step| {
            let links = step.drawings.iter();
            links
                .map(|drawing| (drawing.image.as_str(), drawing.enlarged.as_str()))
                .collect::<Vec<_>>()
        });
        assert_eq!(
            images.collect::<Vec<_>>(),
            [
                vec![(
                    "/page-images/boiler.pdf?page=4&size=thumbnail",
                    "/page-images/boiler.pdf?page=4&size=enlarged"
                )],
                vec![(
                    "/page-images/boiler.pdf?page=3&figure=2",
                    "/page-images/boiler.pdf?page=3&size=enlarged"
                )],
                vec![], // the same figure again
            ]
        );
    }

    #[test]
    fn the_thumbnail_is_under_the_warnings_and_opens_the_large_image_in_a_new_tab() {
        let html = fragment(steps_with_drawings(&[2]));
        assert_eq!(html.matches("<img ").count(), 1, "got: {html}");
        let link = html
            .find(r#"<a href="/page-images/manuals/pump%202.pdf?page=7&#38;size=enlarged" target="_blank" rel="noopener""#)
            .unwrap_or_else(|| panic!("no link: {html}"));
        let image = html
            .find(r#"<img src="/page-images/manuals/pump%202.pdf?page=7&#38;size=thumbnail""#)
            .unwrap_or_else(|| panic!("no image: {html}"));
        assert!(
            html.contains(r#"alt="Drawing on page 7 of manuals/pump 2.pdf""#),
            "got: {html}"
        );
        let warning = html.find("WARNING: scalding water.").unwrap();
        let next_step = html.find("Let it run.").unwrap();
        assert!(
            warning < link && link < image && image < next_step,
            "out of order: {html}"
        );
    }

    #[test]
    fn without_drawings_there_are_no_thumbnails() {
        let html = fragment(steps_with_drawings(&[]));
        assert!(
            !html.contains("<img") && !html.contains("class=\"drawings\""),
            "got: {html}"
        );
    }

    #[test]
    fn without_the_pdfs_there_are_no_links() {
        let html = fragment(unlinked(Asked::Answer(drain())));
        assert!(!html.contains("<a "), "got: {html}");
        assert!(html.contains("[1] boiler.pdf, page 3"), "got: {html}");
    }

    #[test]
    fn the_steps_fragment_puts_each_warning_under_its_step() {
        let html = fragment(unlinked(Asked::Answer(drain())));

        let summary = html.find("Drain the boiler.").expect("the summary");
        let first = html.find("Open the drain valve.").expect("step 1");
        let warning = html.find("WARNING: scalding water.").expect("the warning");
        let second = html.find("Tighten the bolts.").expect("step 2");
        let sources = html.find("Sources").expect("the sources");
        assert!(
            summary < first && first < warning && warning < second && second < sources,
            "out of order: {html}"
        );
        assert!(html.contains("<ol class=\"steps\">"), "got: {html}");
        assert!(html.contains("class=\"warning\""), "got: {html}");
        assert!(html.contains("[1, 2]"), "got: {html}");
        assert!(html.contains("[no source]"), "got: {html}");
        assert!(html.contains("boiler.pdf, page 3"), "got: {html}");
        assert!(html.contains("manuals/pump 2.pdf, page 7"), "got: {html}");
    }

    #[test]
    fn the_unable_fragment_is_the_reason() {
        let html = fragment(AnswerView::Unable {
            reason: "The passages do not cover the pump.".to_owned(),
        });
        assert!(
            html.contains("Unable to answer: The passages do not cover the pump."),
            "got: {html}"
        );
        assert!(!html.contains("Sources"), "got: {html}");
    }

    #[test]
    fn the_passages_fragment_shows_the_note_then_the_passages_best_first() {
        let html = fragment(unlinked(Asked::Passages {
            chunks: vec![
                found("boiler.pdf", 3, "Open the valve.", 0.9),
                found("pump.pdf", 1, "Prime the pump.", 0.5),
            ],
            note: Some(HASH_NO_CHAT_NOTE),
        }));
        let note = html.find(HASH_NO_CHAT_NOTE).expect("the note");
        let first = html.find("boiler.pdf, page 3, score 0.90").expect("1");
        let second = html.find("pump.pdf, page 1, score 0.50").expect("2");
        assert!(note < first && first < second, "out of order: {html}");
    }

    #[test]
    fn no_passages_says_so() {
        let html = fragment(AnswerView::Passages {
            passages: vec![],
            note: None,
        });
        assert!(html.contains("No matching passages found."), "got: {html}");
    }

    #[test]
    fn the_too_slow_fragment_says_how_long_and_how_to_change_it() {
        let html = fragment(AnswerView::TooSlow { seconds: 90 });
        assert!(html.contains(r#"class="error""#), "got: {html}");
        assert!(html.contains("The answer took too long."), "got: {html}");
        assert!(html.contains("stopped after 90 seconds"), "got: {html}");
        assert!(html.contains("--web-timeout-secs"), "got: {html}");
    }

    #[test]
    fn the_error_fragment_shows_the_chain() {
        let err = anyhow::anyhow!("connection refused").context("Cannot reach Qdrant");
        let html = fragment(AnswerView::from_error(&err));
        assert!(html.contains("class=\"error\""), "got: {html}");
        assert!(html.contains("Cannot reach Qdrant"), "got: {html}");
        assert!(html.contains("Caused by"), "got: {html}");
        assert!(html.contains("connection refused"), "got: {html}");
    }

    // Model output and PDF text are shown as text: a tag in them must not become HTML. Every
    // text field gets one.
    #[test]
    fn untrusted_text_is_escaped_everywhere() {
        const TAG: &str = "<script>alert(1)</script>";
        let answer = Answer::Steps {
            summary: TAG.to_owned(),
            steps: vec![AnswerStep {
                instruction: TAG.to_owned(),
                warnings: vec![TAG.to_owned()],
                sources: vec![1],
            }],
            sources: vec![Source {
                file: PathBuf::from(TAG),
                page: 1,
            }],
        };
        let views = [
            AnswerView::from_asked(
                Asked::Answer(answer),
                true,
                &DrawnSources::from([(1, vec![])]),
            ),
            AnswerView::Unable {
                reason: TAG.to_owned(),
            },
            unlinked(Asked::Passages {
                chunks: vec![found(TAG, 1, TAG, 0.5)],
                note: None,
            }),
            AnswerView::FormProblem {
                message: TAG.to_owned(),
            },
            AnswerView::from_error(&anyhow::anyhow!(TAG).context(TAG)),
        ];
        for view in views {
            let html = fragment(view);
            assert!(!html.contains("<script"), "not escaped: {html}");
            assert!(html.contains("&#60;script&#62;"), "got: {html}");
        }

        let page = AskPage {
            question: format!("\">{TAG}"),
            retrieval_only: false,
            answer: None,
        }
        .render()
        .unwrap();
        assert!(!page.contains(TAG), "not escaped: {page}");
    }

    // ---- the page ----

    #[test]
    fn the_page_keeps_what_was_asked_and_shows_the_answer_under_the_form() {
        let page = AskPage {
            question: "How do I drain it?".to_owned(),
            retrieval_only: true,
            answer: Some(AnswerView::Unable {
                reason: "Not covered.".to_owned(),
            }),
        }
        .render()
        .unwrap();

        assert!(
            page.contains(r#"value="How do I drain it?""#),
            "got: {page}"
        );
        assert!(page.contains("checked"), "got: {page}");
        let form = page.find("</form>").unwrap();
        let answer = page.find("Unable to answer: Not covered.").unwrap();
        assert!(form < answer, "got: {page}");
    }

    #[test]
    fn the_empty_page_has_no_answer_and_nothing_checked() {
        let page = AskPage::empty().render().unwrap();
        assert!(page.contains(r#"value="""#), "got: {page}");
        assert!(!page.contains("checked"), "got: {page}");
        assert!(!page.contains("Unable"), "got: {page}");
    }

    // ---- the status page ----

    fn report() -> Report {
        Report {
            checks: vec![
                Check {
                    name: "Settings",
                    status: Status::Ok,
                    message: "every setting is there".to_owned(),
                    hint: None,
                },
                Check {
                    name: "Qdrant",
                    status: Status::Warn,
                    message: "no collection machinery_docs yet".to_owned(),
                    hint: Some("run ingest".to_owned()),
                },
                Check {
                    name: "Embeddings",
                    status: Status::Fail,
                    message: "401 Access denied".to_owned(),
                    hint: Some("check AZURE_OPENAI_API_KEY".to_owned()),
                },
                Check::skipped("Chat", "the embeddings check failed"),
            ],
        }
    }

    #[test]
    fn every_check_gets_a_badge_in_the_order_it_ran() {
        let view = ReportView::from_report(&report());

        let rows: Vec<_> = view
            .checks
            .iter()
            .map(|check| (check.name, check.class, check.label))
            .collect();
        assert_eq!(
            rows,
            [
                ("Settings", "ok", "OK"),
                ("Qdrant", "warn", "Warning"),
                ("Embeddings", "fail", "Failed"),
                ("Chat", "skip", "Skipped"),
            ]
        );
        assert_eq!(view.summary, "1 check failed, 1 warning.");
        assert!(view.failed);
        assert_eq!(view.checks[1].hint.as_deref(), Some("run ingest"));
    }

    #[test]
    fn a_report_without_failures_is_not_failed() {
        let mut report = report();
        report.checks.retain(|check| check.status != Status::Fail);
        let view = ReportView::from_report(&report);
        assert!(!view.failed);
        assert_eq!(view.summary, "All checks passed, with 1 warning.");
    }

    #[test]
    fn the_report_fragment_shows_each_row_with_its_hint_then_the_summary() {
        let html = ReportFragment {
            report: ReportView::from_report(&report()),
        }
        .render()
        .unwrap();

        let settings = html.find("Settings").expect("Settings");
        let qdrant = html
            .find("no collection machinery_docs yet")
            .expect("Qdrant");
        let hint = html.find("run ingest").expect("its hint");
        let embeddings = html.find("401 Access denied").expect("Embeddings");
        let chat = html.find("the embeddings check failed").expect("Chat");
        let summary = html.find("1 check failed, 1 warning.").expect("summary");
        assert!(
            settings < qdrant
                && qdrant < hint
                && hint < embeddings
                && embeddings < chat
                && chat < summary,
            "out of order: {html}"
        );
        for badge in [
            r#"class="badge ok">OK<"#,
            r#"class="badge warn">Warning<"#,
            r#"class="badge fail">Failed<"#,
            r#"class="badge skip">Skipped<"#,
        ] {
            assert!(html.contains(badge), "no {badge}: {html}");
        }
        assert!(html.contains(r#"class="summary failed""#), "got: {html}");
    }

    // A message can hold what a server answered: shown as text, like the answers.
    #[test]
    fn the_report_is_escaped() {
        const TAG: &str = "<script>alert(1)</script>";
        let report = Report {
            checks: vec![Check {
                name: "Qdrant",
                status: Status::Fail,
                message: TAG.to_owned(),
                hint: Some(TAG.to_owned()),
            }],
        };
        let html = ReportFragment {
            report: ReportView::from_report(&report),
        }
        .render()
        .unwrap();
        assert!(!html.contains("<script"), "not escaped: {html}");
        assert_eq!(html.matches("&#60;script&#62;").count(), 2, "got: {html}");
    }

    #[test]
    fn the_status_page_has_the_button_and_no_report_until_it_is_pressed() {
        let page = StatusPage { report: None }.render().unwrap();

        assert!(
            page.contains(r#"<form method="post" action="/status/check""#),
            "the button works without JavaScript too: {page}"
        );
        assert!(page.contains(r#"hx-post="/status/check""#), "got: {page}");
        assert!(page.contains("Run checks"), "got: {page}");
        assert!(page.contains(r#"id="report""#), "got: {page}");
        assert!(!page.contains(r#"class="badge"#), "no report yet: {page}");
    }

    #[test]
    fn both_pages_link_to_each_other() {
        let status = StatusPage { report: None }.render().unwrap();
        let ask = AskPage::empty().render().unwrap();
        for page in [status, ask] {
            assert!(page.contains(r#"<a href="/">Ask</a>"#), "got: {page}");
            assert!(
                page.contains(r#"<a href="/status">Status</a>"#),
                "got: {page}"
            );
        }
    }
}
