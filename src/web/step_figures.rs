//! Finds the figure of each step of an answer: looks up which numbered step of the manual it was
//! written from, by comparing their words. Only the pages the step cites are looked at, and
//! without a clear match there is no figure: a wrong one is worse than none.
//!
//! Tried on 15 answers of a local model about three manuals: of 35 steps with a figure, 29 got
//! the right one, 6 none and 0 a wrong one. A model that rewords the steps a lot gets fewer.

use std::collections::{HashMap, HashSet};

use crate::{
    answer::{AnswerStep, Source},
    pdf::figures::ManualStep,
};

/// Two steps are the same only when they have at least this share of their words in common, and
/// this share of the answer's words is in the manual.
const MIN_IN_COMMON: f64 = 0.5;
const MIN_COVERED: f64 = 0.6;

/// The best match has to be this much better than the next one to be clear.
const MIN_LEAD: f64 = 0.1;

/// Words that say nothing about which step it is.
const FILLER: [&str; 27] = [
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "it", "is", "be",
    "if", "by", "from", "until", "your", "you", "has", "have", "been", "into", "this", "that",
];

/// The cited pages with a drawing: the number of the source, and the numbered steps on the page.
pub type DrawnSources = HashMap<usize, Vec<ManualStep>>;

/// A figure on the page of a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FigureOfStep {
    /// The number of the source, from 1.
    pub source: usize,
    /// The number of the figure on its page.
    pub figure: usize,
}

/// The figure of each of `steps`, in the same order.
pub fn figures_of_steps(
    steps: &[AnswerStep],
    sources: &[Source],
    drawn: &DrawnSources,
) -> Vec<Option<FigureOfStep>> {
    // In the order of the manual, so that steps in a row are next to each other here too.
    let mut pages: Vec<(&Source, usize)> = sources.iter().zip(1..).collect();
    pages.sort_by_key(|(source, _)| (&source.file, source.page));
    let manual: Vec<(usize, &ManualStep, HashSet<String>)> = pages
        .into_iter()
        .filter_map(|(_, number)| Some((number, drawn.get(&number)?)))
        .flat_map(|(number, steps)| steps.iter().map(move |step| (number, step)))
        .map(|(number, step)| (number, step, words(&step.text)))
        .collect();

    // The manual's steps that each step can be, best and nearly as good ones.
    let candidates: Vec<Vec<usize>> = steps
        .iter()
        .map(|step| {
            let answer = words(&step.instruction);
            let scores: Vec<(usize, f64)> = manual
                .iter()
                .enumerate()
                .filter(|(_, (source, _, _))| step.sources.contains(source))
                .map(|(at, (_, _, manual))| (at, likeness(&answer, manual)))
                .collect();
            let best = scores.iter().map(|(_, score)| *score).fold(0.0, f64::max);
            scores
                .into_iter()
                .filter(|(_, score)| *score >= MIN_IN_COMMON && best - score < MIN_LEAD)
                .map(|(at, _)| at)
                .collect()
        })
        .collect();

    (0..steps.len())
        .map(|step| {
            let at = match candidates[step][..] {
                [] => return None,
                [only] => only,
                _ => next_to_a_neighbour(step, &candidates)?,
            };
            let (source, manual, _) = &manual[at];
            Some(FigureOfStep {
                source: *source,
                figure: manual.figure?,
            })
        })
        .collect()
}

/// Manuals repeat steps word for word, such as "press the button for 3 seconds" in every chapter.
/// The right one follows or precedes the step that the nearest clear neighbour was written from.
fn next_to_a_neighbour(step: usize, candidates: &[Vec<usize>]) -> Option<usize> {
    let clear: Vec<(usize, usize)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(other, found)| match found[..] {
            [only] => Some((other, only)),
            _ => None,
        })
        .collect();
    let nearest = clear.iter().map(|(other, _)| other.abs_diff(step)).min()?;
    // How far a candidate is from where the neighbour says it should be.
    let off = |candidate: usize| {
        clear
            .iter()
            .filter(|(other, _)| other.abs_diff(step) == nearest)
            .map(|(other, at)| (candidate + other).abs_diff(at + step))
            .min()
    };
    let mut by_distance: Vec<(Option<usize>, usize)> = candidates[step]
        .iter()
        .map(|candidate| (off(*candidate), *candidate))
        .collect();
    by_distance.sort_unstable();
    match by_distance[..] {
        [(Some(first), found), (second, _), ..] if first <= 1 && second > Some(first) => {
            Some(found)
        }
        _ => None,
    }
}

/// From 0, nothing in common, to 1, the same words.
fn likeness(answer: &HashSet<String>, manual: &HashSet<String>) -> f64 {
    let common = answer.intersection(manual).count() as f64;
    if common == 0.0 || common / (answer.len() as f64) < MIN_COVERED {
        return 0.0;
    }
    2.0 * common / (answer.len() + manual.len()) as f64
}

fn words(text: &str) -> HashSet<String> {
    // PDFs often have one character for these pairs.
    let text = text.to_lowercase().replace('ﬁ', "fi").replace('ﬂ', "fl");
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty() && !FILLER.contains(word))
        .map(|word| without_ending(word).to_owned())
        .collect()
}

/// So that "remove", "removes" and "removed" count as nearly the same word in English.
fn without_ending(word: &str) -> &str {
    ["ing", "ed", "es", "s"]
        .iter()
        .find_map(|ending| {
            word.strip_suffix(ending)
                .filter(|rest| rest.chars().count() >= 4)
        })
        .unwrap_or(word)
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const OPEN: &str = "To open the settings, press the button for 3 seconds.";

    fn manual(steps: &[(&str, Option<usize>)]) -> Vec<ManualStep> {
        steps
            .iter()
            .map(|(text, figure)| ManualStep {
                text: (*text).to_owned(),
                figure: *figure,
            })
            .collect()
    }

    // All steps cite page 1 and page 2 of one manual, sources 1 and 2.
    fn figures(
        steps: &[&str],
        pages: [&[(&str, Option<usize>)]; 2],
    ) -> Vec<Option<(usize, usize)>> {
        let steps: Vec<AnswerStep> = steps
            .iter()
            .map(|text| AnswerStep {
                instruction: (*text).to_owned(),
                warnings: vec![],
                sources: vec![1, 2],
            })
            .collect();
        let sources = [1, 2].map(|page| Source {
            file: "manual.pdf".into(),
            page,
        });
        let drawn = HashMap::from([(1, manual(pages[0])), (2, manual(pages[1]))]);
        figures_of_steps(&steps, &sources, &drawn)
            .into_iter()
            .map(|found| found.map(|found| (found.source, found.figure)))
            .collect()
    }

    #[test]
    fn a_step_gets_the_figure_of_the_manual_step_it_was_written_from() {
        let found = figures(
            &[
                "Pull the micro filter down and off.",
                "Remove the filters.",
                "Pull up the lower spray arm to remove it.",
            ],
            [
                &[("Pull the micro filter down and off.", Some(2))],
                &[
                    ("Removing the filter", None),
                    ("Pull up the lower spray arm to remove.", Some(1)),
                ],
            ],
        );
        assert_eq!(found, [Some((1, 2)), None, Some((2, 1))]);
    }

    #[rstest]
    #[case::other_words("Take the strainer out.")]
    // A real answer, about the signal volume. The manual's step is about Wi-Fi.
    #[case::a_few_loose_words(
        "Press 0, 1, 2 or 3 buttons repeatedly until the desired number of LEDs light up, \
         indicating the selected volume."
    )]
    #[case::no_words("...")]
    fn without_a_clear_match_there_is_no_figure(#[case] step: &str) {
        let page = [(
            "Press button repeatedly until the LED (1) lights up.",
            Some(1),
        )];
        assert_eq!(figures(&[step], [&page, &[]]), [None]);
    }

    #[test]
    fn a_repeated_step_is_the_one_next_to_the_neighbour() {
        let pages: [&[_]; 2] = [
            &[
                (OPEN, Some(1)),
                ("Choose the signal volume.", None),
                (OPEN, Some(2)),
                ("Choose the drying time.", None),
            ],
            &[],
        ];
        assert_eq!(
            figures(&[OPEN, "Choose the drying time."], pages),
            [Some((1, 2)), None]
        );
        assert_eq!(
            figures(&["Choose the signal volume.", OPEN], pages),
            [None, Some((1, 2))]
        );
        // Right between the two, and with no neighbour at all.
        assert_eq!(figures(&[OPEN], pages), [None]);
    }

    #[test]
    fn only_the_cited_pages_count() {
        let step = AnswerStep {
            instruction: OPEN.to_owned(),
            warnings: vec![],
            sources: vec![2],
        };
        let sources = [7, 8].map(|page| Source {
            file: "manual.pdf".into(),
            page,
        });
        let page = manual(&[(OPEN, Some(1))]);
        let both = HashMap::from([(1, page.clone()), (2, page.clone())]);
        let found = figures_of_steps(std::slice::from_ref(&step), &sources, &both);
        assert_eq!(
            found,
            [Some(FigureOfStep {
                source: 2,
                figure: 1
            })]
        );

        let other = HashMap::from([(1, page)]);
        assert_eq!(figures_of_steps(&[step], &sources, &other), [None]);
    }

    #[test]
    fn ligatures_and_other_languages_are_words_too() {
        assert_eq!(words("ﬁlter ﬂoor"), words("Filter floor"));
        assert_eq!(words("Öffnen Sie das Ventil").len(), 4);
    }
}
