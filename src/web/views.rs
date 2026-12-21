//! What the pages show, made from the results of `App`. The text is prepared here, in Rust, so
//! the templates only lay it out and the tests can check it without a browser.
//!
//! Model output and PDF text are untrusted: askama escapes everything it prints, and nothing
//! here or in the templates may turn that off (no `|safe`).

use askama::Template;
use askama_web::WebTemplate;

use crate::{
    answer::{Answer, AnswerStep, Source},
    app::Asked,
    chunk::RetrievedChunk,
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
}

#[derive(Debug, PartialEq)]
pub struct StepView {
    pub instruction: String,
    pub warnings: Vec<String>,
    /// `[1, 2]`, or `[no source]` when the step cites nothing, as in the CLI.
    pub citations: String,
}

#[derive(Debug, PartialEq)]
pub struct SourceView {
    pub number: usize,
    pub file: String,
    pub page: usize,
}

#[derive(Debug, PartialEq)]
pub struct PassageView {
    /// `manual.pdf, page 3, score 0.87`, as in the CLI.
    pub heading: String,
    pub text: String,
}

impl AnswerView {
    pub fn from_asked(asked: Asked) -> AnswerView {
        match asked {
            Asked::Answer(Answer::Unable { reason }) => AnswerView::Unable {
                reason: reason.trim().to_owned(),
            },
            Asked::Answer(Answer::Steps {
                summary,
                steps,
                sources,
            }) => AnswerView::Steps {
                summary: summary.trim().to_owned(),
                steps: steps.iter().map(step_view).collect(),
                sources: sources.iter().zip(1..).map(source_view).collect(),
            },
            Asked::Passages { chunks, note } => AnswerView::Passages {
                passages: chunks.iter().map(passage_view).collect(),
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

fn step_view(step: &AnswerStep) -> StepView {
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
    }
}

fn source_view((source, number): (&Source, usize)) -> SourceView {
    SourceView {
        number,
        file: source.file.display().to_string(),
        page: source.page,
    }
}

fn passage_view(found: &RetrievedChunk) -> PassageView {
    PassageView {
        heading: format!(
            "{}, page {}, score {:.2}",
            found.chunk.source_file.display(),
            found.chunk.page_number,
            found.score
        ),
        text: found.chunk.text.trim().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{app::HASH_NO_CHAT_NOTE, chunk::Chunk};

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

    fn fragment(view: AnswerView) -> String {
        AnswerFragment { view }.render().unwrap()
    }

    // ---- the view ----

    #[test]
    fn a_procedure_keeps_its_steps_warnings_citations_and_numbered_sources() {
        let view = AnswerView::from_asked(Asked::Answer(drain()));

        assert_eq!(
            view,
            AnswerView::Steps {
                summary: "Drain the boiler.".to_owned(),
                steps: vec![
                    StepView {
                        instruction: "Open the drain valve.".to_owned(),
                        warnings: vec!["WARNING: scalding water.".to_owned()],
                        citations: "[1, 2]".to_owned(),
                    },
                    StepView {
                        instruction: "Tighten the bolts.".to_owned(),
                        warnings: vec![],
                        citations: "[no source]".to_owned(),
                    },
                ],
                sources: vec![
                    SourceView {
                        number: 1,
                        file: "boiler.pdf".to_owned(),
                        page: 3,
                    },
                    SourceView {
                        number: 2,
                        file: "manuals/pump 2.pdf".to_owned(),
                        page: 7,
                    },
                ],
            }
        );
    }

    #[test]
    fn unable_keeps_the_reason() {
        let view = AnswerView::from_asked(Asked::Answer(Answer::Unable {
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
        let view = AnswerView::from_asked(Asked::Passages {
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
                    },
                    PassageView {
                        heading: "pump.pdf, page 1, score 0.50".to_owned(),
                        text: "Prime the pump.".to_owned(),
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

    // ---- the fragment ----

    #[test]
    fn the_steps_fragment_puts_each_warning_under_its_step() {
        let html = fragment(AnswerView::from_asked(Asked::Answer(drain())));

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
        let html = fragment(AnswerView::from_asked(Asked::Passages {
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
            AnswerView::from_asked(Asked::Answer(answer)),
            AnswerView::Unable {
                reason: TAG.to_owned(),
            },
            AnswerView::from_asked(Asked::Passages {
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
}
