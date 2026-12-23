use std::path::PathBuf;

use crate::{
    ai::schema::StructuredAnswer,
    chunk::RetrievedChunk,
    warnings::{carries, find_whole_warnings, stands_in},
};

/// A page of a document that an answer cites.
#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    pub file: PathBuf,
    pub page: usize,
}

/// One step of an answer, after its citations were checked against the passages that
/// were sent to the model.
#[derive(Debug, Clone, PartialEq)]
pub struct AnswerStep {
    pub instruction: String,
    pub warnings: Vec<String>,
    /// The sources this step cites, as numbers from 1 into the `sources` of the answer,
    /// in ascending order. Empty when none of the numbers the model gave pointed at a
    /// passage.
    pub sources: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// A procedure. `sources` holds only the pages that were cited, numbered in the
    /// order they are first cited.
    Steps {
        summary: String,
        steps: Vec<AnswerStep>,
        sources: Vec<Source>,
    },
    /// There is no procedure to show. `reason` is meant for the user.
    Unable { reason: String },
}

pub struct CitedAnswerStep {
    answer_step: AnswerStep,
    cited: Vec<usize>,
}

/// Put after a text the reader has to compare with the manual. It is one of two:
///
/// - a warning the model wrote that does not stand in the passages it was given. It stays,
///   because it may be a real one in other words;
/// - an instruction or a warning, also one the program added, that names a step by its number
///   (`names_a_step_number`). The number is the manual's, and the answer has numbers of its own.
///
/// A text that is both gets it once.
pub const CHECK_THE_MANUAL: &str = "[check the manual]";

const FALLBACK_REASON: &str = "No reason given.";
const NO_STEPS_REASON: &str = "No steps given.";

/// Checks and groups the citations for the answer.
/// Filters out duplicate citations and dedups source numbers per step and the pages in the source list.
/// Source numbers pointing nowhere are dropped.
/// Returns Unable answer if the AI returned that it was unable to answer
/// or no steps were given in the answer.
pub fn check_citations(answer: StructuredAnswer, passages: &[RetrievedChunk]) -> Answer {
    if answer.unable_to_answer {
        let trimmed = answer.summary.trim();
        let reason = if trimmed.is_empty() {
            FALLBACK_REASON.to_owned()
        } else {
            trimmed.to_owned()
        };
        return Answer::Unable { reason };
    }

    if answer.steps.is_empty() {
        return Answer::Unable {
            reason: NO_STEPS_REASON.to_string(),
        };
    }

    let mut sources: Vec<Source> = Vec::new();
    let mut cited_steps: Vec<CitedAnswerStep> = Vec::new();

    for step in answer.steps {
        let mut labels = Vec::new();
        let mut positions = Vec::new();
        for number in step.source_indices {
            let Some(passage) = passage_for(number, passages) else {
                continue;
            };
            let passage_chunk = &passages[passage];
            let source = Source {
                file: passage_chunk.chunk.source_file.clone(),
                page: passage_chunk.chunk.page_number,
            };
            let label = match sources.iter().position(|known| *known == source) {
                Some(position) => position + 1,
                None => {
                    sources.push(source);
                    sources.len()
                }
            };
            labels.push(label);
            // Several numbers can lead to the same passage. It counts once.
            if !positions.contains(&passage) {
                positions.push(passage);
            }
        }
        labels.sort_unstable();
        labels.dedup();
        let answer_step = AnswerStep {
            instruction: step.instruction,
            warnings: step.warnings,
            sources: labels,
        };

        cited_steps.push(CitedAnswerStep {
            answer_step,
            cited: positions,
        });
    }
    // How many warnings the model wrote: the ones added after them are the manual's own.
    let written: Vec<usize> = cited_steps
        .iter()
        .map(|step| step.answer_step.warnings.len())
        .collect();
    // The citations are settled, so the warnings of the cited passages can be checked.
    add_missing_warnings(&mut cited_steps, passages);
    // Marked last, because `carries` has to see the warnings as the model wrote them.
    let texts: Vec<&str> = passages.iter().map(|p| p.chunk.text.as_str()).collect();
    for (CitedAnswerStep { answer_step, .. }, written) in cited_steps.iter_mut().zip(written) {
        if names_a_step_number(&answer_step.instruction) {
            mark(&mut answer_step.instruction);
        }
        for (position, warning) in answer_step.warnings.iter_mut().enumerate() {
            let made_up = position < written && !stands_in(warning, &texts);
            if made_up || names_a_step_number(warning) {
                mark(warning);
            }
        }
    }
    Answer::Steps {
        summary: answer.summary,
        steps: cited_steps
            .into_iter()
            .map(|step| step.answer_step)
            .collect(),
        sources,
    }
}

/// Tells the reader to compare `text` with the manual: see `CHECK_THE_MANUAL`.
fn mark(text: &mut String) {
    *text = format!("{} {CHECK_THE_MANUAL}", text.trim_end());
}

/// Whether `text` points at a step by its number, as "Repeat steps 4-6" does: the word "step" or
/// "steps", in any case, then a space or a line break, then a number. It cannot tell whether the
/// number is right, or whether it counts the steps of another chapter, so the answer is true for
/// those too.
///
/// "Step 3:", "Step 3." and "Step 3)" at the start of the text are a label the model gave its own
/// step, and not a reference. What comes after the label is looked at as usual.
pub fn names_a_step_number(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    // Each word with the one after it. Brackets before them do not matter: "(steps 4-6)".
    words.windows(2).enumerate().any(|(position, pair)| {
        let word = pair[0].trim_start_matches(|c: char| !c.is_alphanumeric());
        let number = pair[1].trim_start_matches(|c: char| !c.is_alphanumeric());
        let is_step = ["step", "steps"]
            .iter()
            .any(|step| word.eq_ignore_ascii_case(step));
        // "-6" for "4-6", ":" for the "3:" of a label. The same as `number` when it has no digits.
        let after_the_digits = number.trim_start_matches(|c: char| c.is_ascii_digit());
        let is_label = position == 0 && [":", ".", ")"].contains(&after_the_digits);
        is_step && after_the_digits.len() < number.len() && !is_label
    })
}

fn passage_for(number: i64, passages: &[RetrievedChunk]) -> Option<usize> {
    let number = usize::try_from(number).ok()?; // negative -> None
    let position = number.checked_sub(1)?; // 0 -> None
    (position < passages.len()).then_some(position) // too big -> None
}

/// Every warning of a cited passage has to be under a step that cites the passage. When none
/// of those steps carries it, it goes to the first of them.
fn add_missing_warnings(cited_steps: &mut [CitedAnswerStep], passages: &[RetrievedChunk]) {
    // The passages that are cited, each once, in the order they are first cited. That is the
    // order of the sources, and it decides the order the added warnings come out in.
    let mut in_order_of_citation: Vec<usize> = Vec::new();
    for &position in cited_steps.iter().flat_map(|step| &step.cited) {
        if !in_order_of_citation.contains(&position) {
            in_order_of_citation.push(position);
        }
    }

    for position in in_order_of_citation {
        let passage = &passages[position].chunk;
        // The passage that follows this one on the page, if it was retrieved too. It has the
        // rest of a warning that this one cuts off.
        let next = passages.iter().map(|other| &other.chunk).find(|other| {
            other.source_file == passage.source_file
                && other.page_number == passage.page_number
                && other.chunk_index == passage.chunk_index + 1
        });
        for found in find_whole_warnings(&passage.text, next.map(|next| next.text.as_str())) {
            // Only a step that cites the passage can carry its warnings. The warnings are read as
            // they are now, so one that was just added counts, and a warning that stands in two
            // overlapping passages is added once.
            let carried = cited_steps
                .iter()
                .filter(|step| step.cited.contains(&position))
                .flat_map(|step| &step.answer_step.warnings)
                .any(|warning| carries(warning, &found));
            // The first of those steps gets a warning that is missing. There always is one: the
            // passage is here because some step cites it.
            if !carried
                && let Some(first) = cited_steps
                    .iter_mut()
                    .find(|step| step.cited.contains(&position))
            {
                first.answer_step.warnings.push(found);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::{ai::schema::Step as ModelStep, chunk::Chunk};

    fn passage(file: &str, page: usize) -> RetrievedChunk {
        RetrievedChunk {
            chunk: Chunk {
                source_file: PathBuf::from(file),
                page_number: page,
                chunk_index: 0,
                text: "some text".to_string(),
            },
            score: 0.5,
        }
    }

    // Passage 1 is a.pdf page 1, passage 2 is b.pdf page 2, passage 3 is c.pdf page 3.
    fn three_passages() -> Vec<RetrievedChunk> {
        vec![
            passage("a.pdf", 1),
            passage("b.pdf", 2),
            passage("c.pdf", 3),
        ]
    }

    fn source(file: &str, page: usize) -> Source {
        Source {
            file: PathBuf::from(file),
            page,
        }
    }

    // A step as the model wrote it: the passage numbers are whatever it said.
    fn model_step(instruction: &str, warnings: &[&str], numbers: &[i64]) -> ModelStep {
        ModelStep {
            instruction: instruction.to_string(),
            warnings: warnings.iter().map(|w| w.to_string()).collect(),
            source_indices: numbers.to_vec(),
        }
    }

    fn model_answer(steps: Vec<ModelStep>) -> StructuredAnswer {
        StructuredAnswer {
            summary: "Drain the boiler.".to_string(),
            unable_to_answer: false,
            steps,
        }
    }

    // Runs the check on an answer made of these steps, and expects a procedure back.
    fn checked(
        steps: Vec<ModelStep>,
        passages: &[RetrievedChunk],
    ) -> (Vec<AnswerStep>, Vec<Source>) {
        match check_citations(model_answer(steps), passages) {
            Answer::Steps { steps, sources, .. } => (steps, sources),
            other => panic!("expected a procedure, got {other:?}"),
        }
    }

    // ---- which passage a number points at ----

    #[rstest]
    #[case::the_first(1, "a.pdf", 1)]
    #[case::the_second(2, "b.pdf", 2)]
    #[case::the_third(3, "c.pdf", 3)]
    fn a_number_points_at_the_passage_in_that_position_counting_from_one(
        #[case] number: i64,
        #[case] file: &str,
        #[case] page: usize,
    ) {
        let steps = vec![model_step("Do it.", &[], &[number])];

        let (steps, sources) = checked(steps, &three_passages());

        assert_eq!(sources, vec![source(file, page)]);
        assert_eq!(steps[0].sources, vec![1]);
    }

    // The model can write any number at all. None of these may panic or point anywhere.
    #[rstest]
    #[case::zero(0)]
    #[case::negative(-1)]
    #[case::one_past_the_end(4)]
    #[case::huge(i64::MAX)]
    #[case::most_negative(i64::MIN)]
    fn a_number_that_points_at_no_passage_is_dropped(#[case] number: i64) {
        let steps = vec![model_step("Do it.", &[], &[number])];

        let (steps, sources) = checked(steps, &three_passages());

        assert!(steps[0].sources.is_empty());
        assert!(sources.is_empty());
    }

    #[test]
    fn a_bad_number_does_not_take_the_good_ones_with_it() {
        let steps = vec![model_step("Do it.", &[], &[0, 2, 99])];

        let (steps, sources) = checked(steps, &three_passages());

        assert_eq!(sources, vec![source("b.pdf", 2)]);
        assert_eq!(steps[0].sources, vec![1]);
    }

    #[test]
    fn the_same_passage_cited_twice_in_a_step_counts_once() {
        let steps = vec![model_step("Do it.", &[], &[2, 2, 2])];

        let (steps, sources) = checked(steps, &three_passages());

        assert_eq!(steps[0].sources, vec![1]);
        assert_eq!(sources.len(), 1);
    }

    #[test]
    fn with_no_passages_every_number_is_dropped_and_nothing_panics() {
        let steps = vec![model_step("Do it.", &[], &[1])];

        let (steps, sources) = checked(steps, &[]);

        assert!(steps[0].sources.is_empty());
        assert!(sources.is_empty());
    }

    // ---- a source is a page, not a passage ----

    // A page is cut into several passages, so passages next to each other often share a
    // page. Citing both is one source.
    #[test]
    fn passages_from_the_same_page_are_one_source() {
        let passages = [
            passage("a.pdf", 3),
            passage("a.pdf", 3),
            passage("b.pdf", 1),
        ];
        let steps = vec![model_step("Do it.", &[], &[1, 2, 3])];

        let (steps, sources) = checked(steps, &passages);

        assert_eq!(sources, vec![source("a.pdf", 3), source("b.pdf", 1)]);
        assert_eq!(steps[0].sources, vec![1, 2]);
    }

    #[test]
    fn the_same_file_on_two_pages_is_two_sources() {
        let passages = [passage("a.pdf", 3), passage("a.pdf", 4)];
        let steps = vec![model_step("Do it.", &[], &[1, 2])];

        let (steps, sources) = checked(steps, &passages);

        assert_eq!(sources, vec![source("a.pdf", 3), source("a.pdf", 4)]);
        assert_eq!(steps[0].sources, vec![1, 2]);
    }

    #[test]
    fn the_same_page_number_in_two_files_is_two_sources() {
        let passages = [passage("a.pdf", 3), passage("b.pdf", 3)];
        let steps = vec![model_step("Do it.", &[], &[1, 2])];

        let (steps, sources) = checked(steps, &passages);

        assert_eq!(sources, vec![source("a.pdf", 3), source("b.pdf", 3)]);
        assert_eq!(steps[0].sources, vec![1, 2]);
    }

    // Two versions of a manual often share a file name and differ only by folder.
    #[test]
    fn the_same_file_name_in_two_folders_is_two_sources() {
        let passages = [passage("old/manual.pdf", 3), passage("new/manual.pdf", 3)];
        let steps = vec![model_step("Do it.", &[], &[1, 2])];

        let (steps, sources) = checked(steps, &passages);

        assert_eq!(
            sources,
            vec![source("old/manual.pdf", 3), source("new/manual.pdf", 3)]
        );
        assert_eq!(steps[0].sources, vec![1, 2]);
    }

    // ---- the numbering of the sources ----

    #[test]
    fn sources_are_numbered_in_the_order_they_are_first_cited() {
        let steps = vec![
            model_step("One.", &[], &[3]),
            model_step("Two.", &[], &[1, 3]),
            model_step("Three.", &[], &[2]),
        ];

        let (steps, sources) = checked(steps, &three_passages());

        assert_eq!(
            sources,
            vec![source("c.pdf", 3), source("a.pdf", 1), source("b.pdf", 2)]
        );
        assert_eq!(steps[0].sources, vec![1]);
        // passage 1 is source 2 and passage 3 is source 1, and a step lists them ascending
        assert_eq!(steps[1].sources, vec![1, 2]);
        assert_eq!(steps[2].sources, vec![3]);
    }

    #[test]
    fn two_new_sources_in_one_step_are_numbered_in_the_order_the_model_wrote_them() {
        let steps = vec![model_step("One.", &[], &[3, 1])];

        let (steps, sources) = checked(steps, &three_passages());

        assert_eq!(sources, vec![source("c.pdf", 3), source("a.pdf", 1)]);
        assert_eq!(steps[0].sources, vec![1, 2]);
    }

    #[test]
    fn only_the_cited_passages_appear_in_the_sources() {
        let steps = vec![model_step("One.", &[], &[2])];

        let (_, sources) = checked(steps, &three_passages());

        assert_eq!(sources, vec![source("b.pdf", 2)]);
    }

    // ---- steps, and what is left of them ----

    // A step the model could not back up is still part of the procedure. Dropping it would
    // hide a step. It is kept, and having no sources is what marks it.
    #[test]
    fn a_step_left_without_any_valid_source_is_kept_and_has_none() {
        let steps = vec![
            model_step("One.", &["WARNING: hot."], &[1]),
            model_step("Two.", &["CAUTION: heavy."], &[0, 42]),
            model_step("Three.", &[], &[]),
        ];
        let mut passages = three_passages();
        passages[2].chunk.text = "Hot. Heavy.".to_string();

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].sources, vec![1]);
        assert_eq!(steps[1].instruction, "Two.");
        assert_eq!(steps[1].warnings, vec!["CAUTION: heavy."]);
        assert!(steps[1].sources.is_empty());
        assert!(steps[2].sources.is_empty());
    }

    // A warning must reach the reader as the manual wrote it.
    #[test]
    fn the_text_of_steps_and_warnings_is_passed_on_exactly_and_in_order() {
        let steps = vec![
            model_step(
                "Open the valve to 30\u{b0}C.",
                &["WARNING: keep < 2 bar & > 0.5 bar", "CAUTION: Wear gloves."],
                &[1],
            ),
            model_step("  Close it again.  ", &[], &[2]),
        ];
        let mut passages = three_passages();
        passages[2].chunk.text = "Keep < 2 bar & > 0.5 bar. Wear gloves.".to_string();

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].instruction, "Open the valve to 30\u{b0}C.");
        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: keep < 2 bar & > 0.5 bar", "CAUTION: Wear gloves."]
        );
        assert_eq!(steps[1].instruction, "  Close it again.  ");
    }

    #[test]
    fn the_summary_is_kept() {
        let answer = model_answer(vec![model_step("One.", &[], &[1])]);

        match check_citations(answer, &three_passages()) {
            Answer::Steps { summary, .. } => assert_eq!(summary, "Drain the boiler."),
            other => panic!("expected a procedure, got {other:?}"),
        }
    }

    // ---- declining ----

    // Whatever steps came with a refusal were not meant to be followed.
    #[test]
    fn an_answer_that_says_it_cannot_answer_has_no_steps_even_if_the_model_listed_some() {
        let answer = StructuredAnswer {
            summary: "The passages do not cover the pump.".to_string(),
            unable_to_answer: true,
            steps: vec![model_step("Guess.", &[], &[1])],
        };

        let checked = check_citations(answer, &three_passages());

        assert_eq!(
            checked,
            Answer::Unable {
                reason: "The passages do not cover the pump.".to_string()
            }
        );
    }

    // The usual way for the model to decline: the flag, the reason in the summary, no steps.
    #[test]
    fn a_decline_with_no_steps_keeps_the_reason_the_model_gave() {
        let answer = StructuredAnswer {
            summary: "The passages do not cover the pump.".to_string(),
            unable_to_answer: true,
            steps: vec![],
        };

        let checked = check_citations(answer, &three_passages());

        assert_eq!(
            checked,
            Answer::Unable {
                reason: "The passages do not cover the pump.".to_string()
            }
        );
    }

    #[rstest]
    #[case::empty("")]
    #[case::blank("  \n ")]
    fn a_decline_always_has_a_reason_to_show(#[case] summary: &str) {
        let answer = StructuredAnswer {
            summary: summary.to_string(),
            unable_to_answer: true,
            steps: vec![],
        };

        match check_citations(answer, &three_passages()) {
            Answer::Unable { reason } => assert!(!reason.trim().is_empty()),
            other => panic!("expected a decline, got {other:?}"),
        }
    }

    // Steps listed next to a blank reason must not leave the reader with an empty message.
    #[rstest]
    #[case::empty("")]
    #[case::blank("  \n ")]
    fn a_decline_that_lists_steps_still_has_a_reason_to_show(#[case] summary: &str) {
        let answer = StructuredAnswer {
            summary: summary.to_string(),
            unable_to_answer: true,
            steps: vec![model_step("Guess.", &[], &[1])],
        };

        match check_citations(answer, &three_passages()) {
            Answer::Unable { reason } => assert!(!reason.trim().is_empty()),
            other => panic!("expected a decline, got {other:?}"),
        }
    }

    // The model says it is answering but gives no steps, so its summary is prose that no
    // passage was cited for. It must not be shown as if it were the reason.
    #[test]
    fn an_answer_with_no_steps_is_a_decline_and_its_summary_is_not_passed_on() {
        let answer = StructuredAnswer {
            summary: "Just open the valve and wait.".to_string(),
            unable_to_answer: false,
            steps: vec![],
        };

        match check_citations(answer, &three_passages()) {
            Answer::Unable { reason } => {
                assert!(!reason.trim().is_empty());
                assert!(!reason.contains("open the valve"), "got: {reason}");
            }
            other => panic!("expected a decline, got {other:?}"),
        }
    }

    // ---- warnings the model left out ----

    // A passage with a text of its own.
    fn passage_with(file: &str, page: usize, text: &str) -> RetrievedChunk {
        let mut passage = passage(file, page);
        passage.chunk.text = text.to_string();
        passage
    }

    // The model is asked to copy every warning of the passages it cites into its steps. When it
    // forgets one, the warning of the manual is added to the step that cites the passage, so
    // that it cannot get lost.
    #[test]
    fn a_warning_the_model_left_out_is_added_to_the_step_that_cites_its_passage() {
        let passages = [passage_with(
            "a.pdf",
            1,
            "1. Open the valve.\nWARNING: Scalding water.",
        )];
        let steps = vec![model_step("Open the valve.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Scalding water."]);
    }

    #[test]
    fn a_warning_the_step_carries_is_not_added_again() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Scalding water.")];
        let steps = vec![model_step(
            "Open the valve.",
            &["WARNING: Scalding water."],
            &[1],
        )];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Scalding water."]);
    }

    // A copy that differs only in case, in spacing or in the last full stop is still the same
    // warning, and the step keeps it as it is.
    #[rstest]
    #[case::another_case("warning: SCALDING water.")]
    #[case::other_spacing("WARNING:   Scalding\nwater.")]
    #[case::without_the_last_full_stop("WARNING: Scalding water")]
    #[case::with_more_text("WARNING: Scalding water. Wear gloves.")]
    fn a_copy_that_differs_a_little_is_still_a_copy(#[case] warning: &str) {
        let passages = [passage_with(
            "a.pdf",
            1,
            "WARNING: Scalding water.\n\nWear gloves.",
        )];
        let steps = vec![model_step("Open the valve.", &[warning], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec![warning]);
    }

    // A paraphrase is not the wording of the manual, which is what the model was asked for. Both
    // stay: what the model wrote, marked, and then the warning of the manual.
    #[test]
    fn a_paraphrase_does_not_count_so_the_warning_of_the_manual_is_added_after_it() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Scalding water.")];
        let steps = vec![model_step(
            "Open the valve.",
            &["Be careful with the hot water."],
            &[1],
        )];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec![
                "Be careful with the hot water. [check the manual]",
                "WARNING: Scalding water."
            ]
        );
    }

    // Only the passages that steps cite are looked at. The model left the others aside.
    #[test]
    fn a_passage_no_step_cites_is_not_looked_at() {
        let passages = [
            passage_with("a.pdf", 1, "Open the valve."),
            passage_with("b.pdf", 2, "WARNING: Hot pipe."),
        ];
        let steps = vec![model_step("Open the valve.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert!(steps[0].warnings.is_empty());
    }

    #[test]
    fn the_warning_goes_to_the_first_step_that_cites_the_passage() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Hot.")];
        let steps = vec![model_step("One.", &[], &[1]), model_step("Two.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Hot."]);
        assert!(steps[1].warnings.is_empty());
    }

    // One of the steps that cite the passage carries it, and that is enough.
    #[test]
    fn a_warning_that_any_step_citing_the_passage_carries_is_not_added_to_the_others() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Hot.")];
        let steps = vec![
            model_step("One.", &[], &[1]),
            model_step("Two.", &["WARNING: Hot."], &[1]),
        ];

        let (steps, _) = checked(steps, &passages);

        assert!(steps[0].warnings.is_empty());
        assert_eq!(steps[1].warnings, vec!["WARNING: Hot."]);
    }

    // The step that carries the warning has to be one that cites the passage it is from: a copy
    // under a step that cites another passage cannot be traced to its page.
    #[test]
    fn a_step_that_does_not_cite_the_passage_does_not_count_as_carrying_its_warning() {
        let passages = [
            passage_with("a.pdf", 1, "WARNING: Hot."),
            passage_with("b.pdf", 2, "Close the valve."),
        ];
        let steps = vec![
            model_step("One.", &[], &[1]),
            model_step("Two.", &["WARNING: Hot."], &[2]),
        ];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Hot."]);
        assert_eq!(steps[1].warnings, vec!["WARNING: Hot."]);
    }

    #[test]
    fn added_warnings_follow_the_ones_the_model_gave_in_the_order_of_the_passage() {
        let passages = [
            passage_with(
                "a.pdf",
                1,
                "WARNING: One.\n1. Open the valve.\nCAUTION: Two.",
            ),
            passage_with("b.pdf", 2, "DANGER: Its own."),
        ];
        let steps = vec![model_step("Open the valve.", &["DANGER: Its own."], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["DANGER: Its own.", "WARNING: One.", "CAUTION: Two."]
        );
    }

    // The passages are taken in the order they are first cited, the order of the sources.
    #[test]
    fn the_warnings_of_several_passages_are_added_in_the_order_the_passages_are_first_cited() {
        let passages = [
            passage_with("a.pdf", 1, "WARNING: One."),
            passage_with("b.pdf", 2, "WARNING: Two."),
        ];
        let steps = vec![model_step("Do it.", &[], &[2, 1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Two.", "WARNING: One."]);
    }

    // The text of neighbouring passages overlaps, so one warning can stand in both of them.
    #[test]
    fn a_warning_in_two_cited_passages_is_added_once() {
        let passages = [
            passage_with("a.pdf", 1, "1. Open the valve.\nWARNING: Hot."),
            passage_with("a.pdf", 1, "WARNING: Hot.\n2. Close it."),
        ];
        let steps = vec![model_step("Do it.", &[], &[1, 2])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Hot."]);
    }

    // A passage of page 1 of a.pdf, at this place among the passages of the file.
    fn passage_at(chunk_index: usize, text: &str) -> RetrievedChunk {
        let mut passage = passage_with("a.pdf", 1, text);
        passage.chunk.chunk_index = chunk_index;
        passage
    }

    // Passages are cut to a size, so one can end inside a warning: here at a decimal point. The
    // passage that follows begins with the end of this one.
    #[rstest]
    #[case::the_cut_one_first(&[1, 2])]
    #[case::the_whole_one_first(&[2, 1])]
    fn a_warning_that_a_passage_cuts_off_is_not_added_beside_the_whole_one(
        #[case] numbers: &[i64],
    ) {
        let passages = [
            passage_at(0, "1. Start the pump.\nWARNING: Keep below 5"),
            passage_at(1, "WARNING: Keep below 5.5 bar.\n2. Stop the pump."),
        ];
        let steps = vec![model_step(
            "Start the pump.",
            &["WARNING: Keep below 5.5 bar."],
            numbers,
        )];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Keep below 5.5 bar."]);
    }

    #[test]
    fn a_cut_off_warning_is_added_whole_even_when_only_the_cut_passage_is_cited() {
        let passages = [
            passage_at(0, "1. Start the pump.\nWARNING: Keep below 5"),
            passage_at(1, "WARNING: Keep below 5.5 bar.\n2. Stop the pump."),
        ];
        let steps = vec![model_step("Start the pump.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Keep below 5.5 bar."]);
    }

    // Warnings often start the same. The cut one is completed with what follows it, and not
    // with another warning that starts like it.
    #[test]
    fn a_cut_off_warning_is_not_mistaken_for_one_that_begins_the_same() {
        let passages = [
            passage_at(0, "WARNING: Do not open the cover.\nWARNING: Do not"),
            passage_at(
                1,
                "WARNING: Do not open the cover.\nWARNING: Do not touch the blade.",
            ),
        ];
        let steps = vec![model_step("Start the pump.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec![
                "WARNING: Do not open the cover.",
                "WARNING: Do not touch the blade."
            ]
        );
    }

    // A passage never runs over to the next page, so another page cannot hold the rest.
    #[test]
    fn a_warning_is_not_completed_from_another_page() {
        let mut next = passage_at(1, "WARNING: Keep below 5.5 bar.");
        next.chunk.page_number = 2;
        let passages = [passage_at(0, "WARNING: Keep below 5"), next];
        let steps = vec![model_step("Start the pump.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Keep below 5"]);
    }

    // A step with no valid source cites nothing, so no passage is its own.
    #[test]
    fn a_step_without_a_valid_source_gets_no_warning() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Hot.")];
        let steps = vec![
            model_step("One.", &[], &[0, 9]),
            model_step("Two.", &[], &[1]),
        ];

        let (steps, _) = checked(steps, &passages);

        assert!(steps[0].warnings.is_empty());
        assert_eq!(steps[1].warnings, vec!["WARNING: Hot."]);
    }

    // A warning of two lines is one warning, shown as one line.
    #[test]
    fn a_warning_over_several_lines_is_added_as_one_line() {
        let passages = [passage_with(
            "a.pdf",
            1,
            "WARNING: Disconnect the power\nbefore removing the cover.",
        )];
        let steps = vec![model_step("Remove the cover.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: Disconnect the power before removing the cover."]
        );
    }

    // The sources, and the numbers that point at them, are the same with and without the warning.
    #[test]
    fn adding_a_warning_changes_neither_the_sources_nor_their_numbers() {
        let with_warning = [
            passage_with("a.pdf", 1, "WARNING: Hot."),
            passage_with("b.pdf", 2, "Close it."),
        ];
        let without = [
            passage_with("a.pdf", 1, "Open it."),
            passage_with("b.pdf", 2, "Close it."),
        ];
        let steps = || {
            vec![
                model_step("One.", &[], &[2, 1]),
                model_step("Two.", &[], &[1]),
            ]
        };

        let (steps_with, sources_with) = checked(steps(), &with_warning);
        let (steps_without, sources_without) = checked(steps(), &without);

        assert_eq!(sources_with, sources_without);
        for (with, without) in steps_with.iter().zip(&steps_without) {
            assert_eq!(with.instruction, without.instruction);
            assert_eq!(with.sources, without.sources);
        }
    }

    // ---- warnings that are not in the manual ----

    #[test]
    fn a_warning_the_model_made_up_is_kept_and_marked() {
        let passages = [passage_with("a.pdf", 1, "Open the valve.")];
        let steps = vec![model_step(
            "Open the valve.",
            &["WARNING: The lid may explode."],
            &[1],
        )];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: The lid may explode. [check the manual]"]
        );
    }

    // The warning is there, so it is not added a second time, but what follows it is not.
    #[test]
    fn a_true_warning_with_something_made_up_after_it_is_marked_and_not_added_again() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Scalding water.")];
        let steps = vec![model_step(
            "Open the valve.",
            &["WARNING: Scalding water. (Copied from the manual context.)"],
            &[1],
        )];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: Scalding water. (Copied from the manual context.) [check the manual]"]
        );
    }

    #[test]
    fn only_the_made_up_warnings_of_the_steps_are_marked() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Hot.\n\nWear gloves.")];
        let steps = vec![
            model_step("One.", &["WARNING: Hot.", "DANGER: Lava."], &[1]),
            model_step("Two.", &["DANGER: Sharks.", "Wear gloves."], &[1]),
        ];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: Hot.", "DANGER: Lava. [check the manual]"]
        );
        assert_eq!(
            steps[1].warnings,
            vec!["DANGER: Sharks. [check the manual]", "Wear gloves."]
        );
    }

    // The mark says that the words are not in what was found, not that the step cites the wrong
    // page, so every passage the model was given counts.
    #[test]
    fn a_warning_from_a_passage_the_step_does_not_cite_is_not_marked() {
        let passages = [
            passage_with("a.pdf", 1, "Open the valve."),
            passage_with("b.pdf", 2, "WARNING: Hot."),
        ];
        let steps = vec![model_step("Open the valve.", &["WARNING: Hot."], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].warnings, vec!["WARNING: Hot."]);
    }

    #[test]
    fn a_made_up_warning_is_marked_in_a_step_without_a_source_too() {
        let steps = vec![model_step("Do it.", &["DANGER: Lava."], &[])];

        let (steps, _) = checked(steps, &three_passages());

        assert_eq!(steps[0].warnings, vec!["DANGER: Lava. [check the manual]"]);
    }

    // The program adds this one itself, joined from two passages that each hold only a part.
    #[test]
    fn a_warning_the_program_adds_is_not_marked_as_made_up() {
        let passages = [
            passage_at(0, "1. Start the pump.\nWARNING: Keep the pressure below 5"),
            passage_at(1, "the pressure below 5.5 bar.\n2. Stop the pump."),
        ];
        let steps = vec![model_step("Start the pump.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: Keep the pressure below 5.5 bar."]
        );
    }

    // The pages leave blank warnings out. A mark would make one show up.
    #[test]
    fn a_blank_warning_is_not_marked() {
        let steps = vec![model_step("Do it.", &["  "], &[1])];

        let (steps, _) = checked(steps, &three_passages());

        assert_eq!(steps[0].warnings, vec!["  "]);
    }

    // ---- step numbers of the manual ----

    #[rstest]
    #[case::a_range("Repeat steps 4-6 to empty the tank.")]
    #[case::a_range_in_words("Repeat steps 5 to 7 until the tablet has dissolved.")]
    #[case::one_step("To resume descaling, please start from step 3.")]
    #[case::a_capital("Step 3 has to be finished first.")]
    #[case::capitals("REPEAT STEPS 4-6.")]
    #[case::a_line_break("Go back to step\n4.")]
    #[case::two_digits("Go back to step 12.")]
    #[case::in_brackets("Drain the tank (see step 2).")]
    #[case::the_word_in_brackets("Do the last three (steps 4-6) again.")]
    #[case::the_number_in_brackets("Go back to step (4).")]
    #[case::another_chapter("Close the port as described in step 2 of the chapter Draining.")]
    #[case::only_the_second_one("Finish this step, then go to step 4.")]
    #[case::after_a_label("Step 8: Repeat steps 4-6.")]
    fn a_text_that_points_at_a_step_by_number_is_seen(#[case] text: &str) {
        assert!(names_a_step_number(text));
    }

    #[rstest]
    #[case::no_step("Open the valve for 30 seconds.")]
    #[case::a_step_without_a_number("Repeat the previous step.")]
    #[case::the_number_first("Tighten the bolt in 4 steps.")]
    #[case::a_ladder("Use a 2-step ladder.")]
    #[case::a_number_further_on("Repeat this step after 5 minutes.")]
    #[case::the_end_of_another_word("Clean the doorstep 2 times.")]
    #[case::the_start_of_another_word("Set the stepper 3 to zero.")]
    #[case::a_new_sentence("Repeat the last step. 5 minutes later, stop.")]
    #[case::a_label_with_a_colon("Step 3: Open the valve.")]
    #[case::a_label_with_a_full_stop("Step 3. Open the valve.")]
    #[case::a_label_with_a_bracket("  step 12) Open the valve.")]
    #[case::the_last_word("Do the next step")]
    #[case::empty("")]
    #[case::another_alphabet("Öffnen Sie das Ventil – Schritt für Schritt.")]
    fn a_text_that_names_no_step_number_is_left_alone(#[case] text: &str) {
        assert!(!names_a_step_number(text));
    }

    // The manual counts its steps and the answer counts its own, so a number that is copied can
    // send the reader to the wrong step. A local model did that on 2026-12-23.
    #[test]
    fn an_instruction_that_names_a_step_number_is_marked_and_the_others_are_not() {
        let steps = vec![
            model_step("Press the 1-CUP button.", &[], &[1]),
            model_step("Repeat steps 4-6 to empty the tank.", &[], &[2]),
        ];

        let (steps, sources) = checked(steps, &three_passages());

        assert_eq!(steps[0].instruction, "Press the 1-CUP button.");
        assert_eq!(
            steps[1].instruction,
            "Repeat steps 4-6 to empty the tank. [check the manual]"
        );
        assert_eq!(steps[1].sources, vec![2]);
        assert_eq!(sources, vec![source("a.pdf", 1), source("b.pdf", 2)]);
    }

    // Word for word from the manual, and still the wrong number for this answer.
    #[test]
    fn a_true_warning_that_names_a_step_number_is_marked() {
        let passages = [passage_with(
            "a.pdf",
            1,
            "The machine turns off by itself. To go on, start from step 3.\n\nWear gloves.",
        )];
        let steps = vec![model_step(
            "Wait.",
            &["To go on, start from step 3.", "Wear gloves."],
            &[1],
        )];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(steps[0].instruction, "Wait.");
        assert_eq!(
            steps[0].warnings,
            vec![
                "To go on, start from step 3. [check the manual]",
                "Wear gloves."
            ]
        );
    }

    #[test]
    fn a_warning_the_program_adds_is_marked_when_it_names_a_step_number() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Do step 2 first.")];
        let steps = vec![model_step("Open the valve.", &[], &[1])];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: Do step 2 first. [check the manual]"]
        );
    }

    // The mark goes on last: a marked copy would not count as the warning of the manual, and that
    // one would be added a second time.
    #[test]
    fn a_marked_warning_still_counts_as_carried() {
        let passages = [passage_with("a.pdf", 1, "WARNING: Do step 2 first.")];
        let steps = vec![model_step(
            "Open the valve.",
            &["WARNING: Do step 2 first."],
            &[1],
        )];

        let (steps, _) = checked(steps, &passages);

        assert_eq!(
            steps[0].warnings,
            vec!["WARNING: Do step 2 first. [check the manual]"]
        );
    }

    #[test]
    fn a_made_up_warning_with_a_step_number_is_marked_once() {
        let steps = vec![model_step("Do it.", &["DANGER: Never do step 9."], &[1])];

        let (steps, _) = checked(steps, &three_passages());

        assert_eq!(
            steps[0].warnings,
            vec!["DANGER: Never do step 9. [check the manual]"]
        );
    }

    #[test]
    fn a_step_without_a_source_is_marked_too() {
        let steps = vec![model_step("Go back to step 4.", &[], &[])];

        let (steps, _) = checked(steps, &three_passages());

        assert_eq!(
            steps[0].instruction,
            "Go back to step 4. [check the manual]"
        );
    }
}
