//! Where the figures on a page are, and which numbered step each one belongs to.
//!
//! A figure belongs to the numbered step directly above it in the same column. When anything else
//! stands in between, such as a heading, it belongs to no step: no figure is better than a wrong
//! one.
//!
//! Tried on three manuals: 42 figures got a step, all of them the right one. A few crops have a
//! bit of the text beside them, and two figures with a step above them were missed. The limits
//! below were chosen on those same manuals.

use hayro::hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, SoftMask, font::GlyphRun, hayro_cmap::BfString,
    interpret_page, util::TransformExt,
};
use hayro::hayro_syntax::page::Page;
use hayro::kurbo::{BezPath, Point, Rect, Shape};

use super::drawings::{MIN_CURVES, clusters, curves_in};

/// A figure is at least this wide and high, in points.
const MIN_SIDE: f64 = 45.0;

/// The smallest piece that can be a part of a figure: its width and height, and its curves.
const MIN_PIECE_SIDE: f64 = 20.0;
const MIN_PIECE_CURVES: f64 = 8.0;

/// Pieces side by side with at most this much between them are one figure, like a row of buttons.
const MAX_GAP: f64 = 45.0;

/// A page with more pieces than this is not one with a few figures, and is left alone.
const MAX_PIECES: usize = 100;

/// A text of at most this many characters that touches a figure is a label in it.
const MAX_LABEL_CHARS: usize = 14;

/// Shapes that touch a figure belong to it, unless they make it this many times larger: then they
/// are more likely a table or a frame.
const MAX_GROWTH: f64 = 2.2;

/// How often a figure is grown by what touches it. A few times is enough for a normal page.
const MAX_ROUNDS: usize = 50;

/// White space around a crop, in points.
const MARGIN: f64 = 3.0;

/// Text above this, in points from the top, is the header of the page.
const HEADER: f64 = 30.0;

/// A numbered step as the manual prints it.
#[derive(Debug, Clone, PartialEq)]
pub struct ManualStep {
    /// The text without the number, with the lines that follow it.
    pub text: String,
    /// The number of the figure that belongs to it, as `figure_box` counts them.
    pub figure: Option<usize>,
}

/// The numbered steps of a page, in reading order.
pub fn manual_steps(page: &Page<'_>) -> Vec<ManualStep> {
    let layout = Layout::read(page);
    let figures = layout.figures();
    let mut of_line = vec![None; layout.lines.len()];
    for (figure, number) in figures.iter().zip(1..) {
        if let Some(line) = layout.step_above(figure, &figures) {
            // The figures are sorted from top to bottom: the first is the one next to the step.
            of_line[line].get_or_insert(number);
        }
    }

    let two_columns = layout.has_two_columns();
    let column = |line: &Line| two_columns && line.area.x0 >= layout.middle() - 8.0;
    let mut steps: Vec<(usize, &Line, &str)> = layout
        .lines
        .iter()
        .enumerate()
        .filter_map(|(at, line)| Some((at, line, step_text(&line.text)?)))
        .collect();
    steps.sort_by_key(|(_, line, _)| column(line)); // stable, so still from top to bottom
    steps
        .into_iter()
        .map(|(at, step, first)| {
            let mut text = first.to_owned();
            let mut baseline = step.baseline;
            let rest = layout.lines.iter().enumerate().filter(|(other, line)| {
                *other != at && column(line) == column(step) && line.baseline >= step.baseline - 1.0
            });
            for (_, line) in rest {
                let same_line = line.baseline <= step.baseline + 1.0;
                let far = line.baseline - baseline > 1.7 * step.size + 1.0;
                let not_indented = line.area.x0 < step.area.x0 + 4.0;
                if far || !same_line && (not_indented || step_text(&line.text).is_some()) {
                    break;
                }
                text.push(' ');
                text.push_str(&line.text);
                baseline = line.baseline;
            }
            ManualStep {
                text,
                figure: of_line[at],
            }
        })
        .collect()
}

/// Where a figure is, in points from the top left corner of the page. The figures of a page are
/// numbered from 1, from top to bottom.
pub fn figure_box(page: &Page<'_>, number: usize) -> Option<Rect> {
    let index = number.checked_sub(1)?;
    Layout::read(page).figures().get(index).copied()
}

/// The text after the number, when a line starts like a step: `3. Pull down the spout.`
fn step_text(line: &str) -> Option<&str> {
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    if !(1..=2).contains(&digits) {
        return None;
    }
    let text = line[digits..]
        .trim_start()
        .strip_prefix(['.', ')'])?
        .trim_start();
    // `2.5 bar` is an amount.
    text.starts_with(|first: char| !first.is_ascii_digit())
        .then_some(text)
}

#[derive(Debug)]
struct Line {
    text: String,
    area: Rect,
    baseline: f64,
    size: f64,
}

/// What stands where on a page.
struct Layout {
    page: Rect,
    /// The visible shapes and images, and how many curves each has.
    parts: Vec<(Rect, f64)>,
    /// From top to bottom, then from left to right.
    lines: Vec<Line>,
}

impl Layout {
    fn read(page: &Page<'_>) -> Layout {
        let (width, height) = page.render_dimensions();
        let area = Rect::new(0.0, 0.0, width.into(), height.into());
        let cache = InterpreterCache::new();
        let mut context = Context::new(
            page.initial_transform(true).to_kurbo(),
            area,
            &cache,
            page.xref(),
            InterpreterSettings::default(),
        );
        let mut content = Content::default();
        interpret_page(page, &mut context, &mut content);

        content.glyphs.retain(|glyph| area.contains(glyph.origin));
        let lines = lines(content.glyphs);
        let parts = content
            .parts
            .into_iter()
            .filter(|(part, _)| part.is_finite() && touch(*part, area, 0.0))
            .map(|(part, curves)| (part.intersect(area), curves))
            // Something as large as half the page is its background or a frame around it.
            .filter(|(part, _)| part.area() <= area.area() / 2.0)
            .filter(|(part, _)| !lines.iter().any(|line| line.has_symbol(*part)))
            .collect();
        Layout {
            page: area,
            parts,
            lines,
        }
    }

    fn middle(&self) -> f64 {
        self.page.width() / 2.0
    }

    fn crosses_the_middle(&self, area: Rect, by: f64) -> bool {
        area.x0 < self.middle() - by && area.x1 > self.middle() + by
    }

    /// The lines that are long enough to tell how the page is laid out.
    fn long_lines(&self) -> impl Iterator<Item = &Line> {
        self.lines
            .iter()
            .filter(|line| line.text.chars().count() > 25)
    }

    fn has_two_columns(&self) -> bool {
        let all = self.long_lines().count();
        let crossing = self
            .long_lines()
            .filter(|line| self.crosses_the_middle(line.area, 5.0))
            .count();
        all > 0 && crossing * 5 < all
    }

    /// The figures, from top to bottom.
    fn figures(&self) -> Vec<Rect> {
        let mut pieces = clusters(&self.parts, self.page);
        pieces.retain(|(area, curves)| {
            area.width().min(area.height()) >= MIN_PIECE_SIDE && *curves >= MIN_PIECE_CURVES
        });
        if pieces.len() > MAX_PIECES {
            return Vec::new();
        }

        let two_columns = self.has_two_columns();
        join_while(
            &mut pieces,
            |(a, _), (b, _)| self.side_by_side(*a, *b, two_columns),
            |a, b| (a.0.union(b.0), a.1 + b.1),
        );
        let mut figures: Vec<Rect> = pieces
            .into_iter()
            .filter(|(area, curves)| {
                area.width().min(area.height()) >= MIN_SIDE && *curves >= MIN_CURVES
            })
            .map(|(area, _)| self.grown(area))
            .collect();
        join_while(&mut figures, |a, b| touch(*a, *b, -1.0), |a, b| a.union(b));
        for figure in &mut figures {
            *figure = figure.inflate(MARGIN, MARGIN).intersect(self.page);
        }
        figures.sort_by(|a, b| a.y0.total_cmp(&b.y0).then(a.x0.total_cmp(&b.x0)));
        figures
    }

    /// Whether two pieces are next to each other in the same column, without text in between.
    fn side_by_side(&self, a: Rect, b: Rect, two_columns: bool) -> bool {
        let (top, bottom) = (a.y0.max(b.y0), a.y1.min(b.y1));
        let (left, right) = (a.x1.min(b.x1), a.x0.max(b.x0));
        let column = |area: Rect| {
            let one_side = two_columns && !self.crosses_the_middle(area, 20.0);
            one_side.then(|| area.center().x < self.middle())
        };
        bottom - top >= 0.6 * a.height().min(b.height())
            && right - left <= MAX_GAP
            && column(a) == column(b)
            && !self.lines.iter().any(|line| {
                line.area.x0 >= left - 3.0
                    && line.area.x1 <= right + 3.0
                    && !line.is_short()
                    && line.area.y1 > top
                    && line.area.y0 < bottom
            })
    }

    /// `figure` with the shapes and the short labels that touch it.
    fn grown(&self, mut figure: Rect) -> Rect {
        for _ in 0..MAX_ROUNDS {
            let before = figure;
            for (part, _) in &self.parts {
                let larger = figure.union(*part);
                if touch(figure, *part, 0.0) && larger.area() <= MAX_GROWTH * figure.area() {
                    figure = larger;
                }
            }
            for line in self.lines.iter().filter(|line| line.is_short()) {
                if touch(figure, line.area, 3.0) {
                    figure = figure.union(line.area);
                }
            }
            if figure == before {
                break;
            }
        }
        figure
    }

    /// The line of the step that `figure` belongs to.
    fn step_above(&self, figure: &Rect, figures: &[Rect]) -> Option<usize> {
        let near: Vec<&Line> = self
            .long_lines()
            .filter(|line| (figure.y0 - 70.0..=figure.y0 + 8.0).contains(&line.baseline))
            .collect();
        // A page can have a table across its width and two columns below that.
        let two_columns = if near.is_empty() {
            self.has_two_columns()
        } else {
            !near
                .iter()
                .any(|line| self.crosses_the_middle(line.area, 5.0))
        };
        if two_columns && self.crosses_the_middle(*figure, 20.0) {
            return None;
        }
        let column = if !two_columns {
            0.0..self.page.x1
        } else if figure.center().x < self.middle() {
            0.0..self.middle()
        } else {
            self.middle() - 8.0..self.page.x1
        };
        let in_a_figure = |line: &Line| {
            figures.iter().any(|figure| {
                let around = figure.inflate(1.0, 1.0);
                around.union(line.area) == around
            })
        };
        let above: Vec<(usize, &Line)> = self
            .lines
            .iter()
            .enumerate()
            .filter(|(_, line)| {
                column.contains(&line.area.x0)
                    && line.baseline <= figure.y0 + 8.0
                    && line.baseline > HEADER
                    && line.area.width() > 8.0
                    && !in_a_figure(line)
            })
            .collect();

        let (at, step) = above
            .iter()
            .rfind(|(_, line)| step_text(&line.text).is_some())?;
        // What follows a step is indented. Text that is not is something new.
        above
            .iter()
            .filter(|(other, _)| other > at)
            .all(|(_, line)| line.area.x0 >= step.area.x0 + 4.0)
            .then_some(*at)
    }
}

impl Line {
    fn is_short(&self) -> bool {
        self.text.chars().count() <= MAX_LABEL_CHARS
    }

    /// Whether `part` is a symbol in the text, such as a number in a circle. With a figure right
    /// below, it would otherwise count as a piece of that figure, and the line with it.
    fn has_symbol(&self, part: Rect) -> bool {
        let around = self.area.inflate(self.size, 0.3 * self.size);
        !self.is_short() && around.union(part) == around
    }
}

/// Whether two areas overlap or are at most `margin` apart.
fn touch(a: Rect, b: Rect, margin: f64) -> bool {
    a.x0 - margin <= b.x1 && b.x0 - margin <= a.x1 && a.y0 - margin <= b.y1 && b.y0 - margin <= a.y1
}

/// Joins two of `items` that belong together, until there are none left.
fn join_while<T: Copy>(
    items: &mut Vec<T>,
    together: impl Fn(&T, &T) -> bool,
    join: impl Fn(T, T) -> T,
) {
    let mut first = 0;
    while first < items.len() {
        let other = (first + 1..items.len()).find(|other| together(&items[first], &items[*other]));
        if let Some(other) = other {
            items[first] = join(items[first], items[other]);
            items.remove(other);
            first = 0; // the larger one may now belong with an earlier one
        } else {
            first += 1;
        }
    }
}

struct Glyph {
    origin: Point,
    size: f64,
    text: String,
}

/// Puts the characters together to lines. A wide gap, as between two columns, starts a new one.
fn lines(mut glyphs: Vec<Glyph>) -> Vec<Line> {
    glyphs.sort_by(|a, b| {
        let (a, b) = (a.origin, b.origin);
        a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x))
    });
    let mut rows: Vec<Vec<Glyph>> = Vec::new();
    for glyph in glyphs {
        // Raised and lowered characters are a little off, so look a few rows back.
        let recent = rows.len().saturating_sub(4);
        let row = rows[recent..]
            .iter_mut()
            .find(|row| (row[0].origin.y - glyph.origin.y).abs() < 2.5);
        match row {
            Some(row) => row.push(glyph),
            None => rows.push(vec![glyph]),
        }
    }

    let mut lines = Vec::new();
    for mut row in rows {
        row.sort_by(|a, b| a.origin.x.total_cmp(&b.origin.x));
        let same_line = |a: &Glyph, b: &Glyph| b.origin.x - a.origin.x <= 0.6 * a.size + 11.0;
        lines.extend(row.chunk_by(same_line).filter_map(line));
    }
    lines.sort_by(|a, b| {
        a.baseline
            .total_cmp(&b.baseline)
            .then(a.area.x0.total_cmp(&b.area.x0))
    });
    lines
}

/// `None` for a line of only spaces.
fn line(glyphs: &[Glyph]) -> Option<Line> {
    let (first, last) = (glyphs.first()?, glyphs.last()?);
    let mut text = first.text.clone();
    for pair in glyphs.windows(2) {
        // Many PDFs leave out the spaces and only move on.
        if pair[1].origin.x - pair[0].origin.x > pair[1].size {
            text.push(' ');
        }
        text.push_str(&pair[1].text);
    }
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let size = glyphs.iter().map(|glyph| glyph.size).fold(0.0, f64::max);
    let baseline = first.origin.y;
    (!text.is_empty()).then(|| Line {
        text,
        area: Rect::new(
            first.origin.x,
            baseline - 0.8 * size,
            last.origin.x + 0.55 * size,
            baseline + 0.25 * size,
        ),
        baseline,
        size,
    })
}

/// Notes down what `hayro` would draw, and where. Only what can be seen: manuals have text left
/// over outside the area a picture is cut to.
#[derive(Default)]
struct Content {
    /// The area that is left of the page by each cut and the ones around it. `None`: nothing.
    clips: Vec<Option<Rect>>,
    parts: Vec<(Rect, f64)>,
    glyphs: Vec<Glyph>,
}

impl Content {
    fn seen(&self, area: Rect) -> Option<Rect> {
        match self.clips.last() {
            None => Some(area),
            Some(clip) => clip
                .filter(|clip| touch(*clip, area, 0.0))
                .map(|clip| area.intersect(clip)),
        }
    }
}

impl<'a> Device<'a> for Content {
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, _: &DrawMode) {
        let area = props.transform.transform_rect_bbox(path.bounding_box());
        if let Some(area) = self.seen(area) {
            self.parts.push((area, curves_in(path)));
        }
    }

    fn draw_image(&mut self, image: Image<'a, '_>, props: ImageDrawProps<'a>) {
        let pixels = Rect::new(0.0, 0.0, image.width().into(), image.height().into());
        if let Some(area) = self.seen(props.transform.transform_rect_bbox(pixels)) {
            self.parts.push((area, f64::INFINITY));
        }
    }

    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, _: &DrawMode) {
        for glyph in run.glyphs() {
            let transform = props.transform * glyph.transform();
            let origin = transform * Point::ZERO;
            let up = transform * Point::new(0.0, 1000.0) - origin;
            let upright = up.x.abs() < 0.1 && up.y < 0.0;
            let point = Rect::from_points(origin, origin).inflate(1.0, 1.0);
            if !upright || self.seen(point).is_none() {
                continue;
            }
            let text = match glyph.as_unicode() {
                Some(BfString::Char(one)) => one.to_string(),
                Some(BfString::String(text)) => text,
                None => String::new(),
            };
            self.glyphs.push(Glyph {
                origin,
                size: -up.y,
                text,
            });
        }
    }

    fn push_clip_path(&mut self, clip: &ClipPath) {
        let clip = self.seen(clip.path.bounding_box());
        self.clips.push(clip);
    }

    fn pop_clip(&mut self) {
        self.clips.pop();
    }

    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn pop_transparency_group(&mut self) {}
}

#[cfg(test)]
mod tests {
    use hayro::hayro_syntax::Pdf;
    use rstest::rstest;

    use crate::pdf::gen_fixture_pdfs::{curves, pdf_with_pages, text};

    use super::*;

    fn steps(content: &str) -> Vec<ManualStep> {
        let pdf = Pdf::new(pdf_with_pages(&[content])).unwrap();
        manual_steps(&pdf.pages()[0])
    }

    fn step(text: &str, figure: Option<usize>) -> ManualStep {
        ManualStep {
            text: text.to_owned(),
            figure,
        }
    }

    // The curves reach 3/4 of their height: this one is 100 points wide and 75 high.
    fn figure(x: f64, y: f64) -> String {
        curves(60, x, y, 100.0)
    }

    fn boxes(content: &str) -> Vec<Rect> {
        let pdf = Pdf::new(pdf_with_pages(&[content])).unwrap();
        (1..)
            .map_while(|number| figure_box(&pdf.pages()[0], number))
            .collect()
    }

    #[test]
    fn a_figure_belongs_to_the_step_above_it() {
        let page = [
            text(50.0, 550.0, "1. Open the valve."),
            text(50.0, 530.0, "2. Pull the filter down"),
            text(62.0, 518.0, "and take it off."),
            figure(100.0, 420.0),
            text(50.0, 400.0, "3. Clean it."),
            figure(100.0, 290.0),
        ]
        .concat();
        assert_eq!(
            steps(&page),
            [
                step("Open the valve.", None),
                step("Pull the filter down and take it off.", Some(1)),
                step("Clean it.", Some(2)),
            ]
        );
    }

    #[rstest]
    #[case::a_heading(text(50.0, 535.0, "Cleaning"))]
    #[case::a_paragraph(text(50.0, 535.0, "The boiler has a filter that catches the dirt."))]
    fn with_something_else_in_between_it_belongs_to_no_step(#[case] between: String) {
        let page = text(50.0, 550.0, "1. Open the valve.") + &between + &figure(100.0, 420.0);
        assert_eq!(steps(&page), [step("Open the valve.", None)]);
        assert_eq!(boxes(&page).len(), 1);
    }

    #[test]
    fn in_two_columns_the_step_is_in_the_same_column() {
        let page = [
            text(20.0, 550.0, "1. Close the main valve first."),
            text(210.0, 540.0, "2. Take out the lower filter."),
            figure(20.0, 420.0),
            text(210.0, 400.0, "3. Put the clean filter back."),
            figure(230.0, 290.0),
        ]
        .concat();
        assert_eq!(
            steps(&page),
            [
                step("Close the main valve first.", Some(1)),
                step("Take out the lower filter.", None),
                step("Put the clean filter back.", Some(2)),
            ]
        );
    }

    #[test]
    fn buttons_in_a_row_are_one_figure_and_labels_belong_to_it() {
        let row = curves(20, 100.0, 400.0, 70.0)
            + &curves(20, 190.0, 400.0, 70.0)
            + &curves(20, 280.0, 400.0, 70.0)
            + &text(110.0, 392.0, "POWER");
        let found = boxes(&row);
        assert_eq!(found.len(), 1, "{found:?}");
        // From the top of the page: the label is lower than the buttons, which end at 200.
        assert!(found[0].x0 < 100.0 && found[0].x1 > 350.0 && found[0].y1 > 208.0);
    }

    // Seen in a real manual: the circled numbers in a step touch the figure below it.
    #[test]
    fn a_symbol_in_the_text_is_no_part_of_the_figure_below() {
        let page = [
            text(50.0, 550.0, "1. Open the valve."),
            text(50.0, 500.0, "2. Insert the pump cover     and press down."),
            curves(12, 170.0, 498.0, 9.0),
            figure(100.0, 420.0),
        ]
        .concat();
        let found = steps(&page);
        assert_eq!(found[0], step("Open the valve.", None));
        assert_eq!(found[1].figure, Some(1), "{found:?}");
        assert!(boxes(&page)[0].y0 > 98.0, "{:?}", boxes(&page));
    }

    #[test]
    fn what_is_cut_away_does_not_count() {
        let hidden = format!(
            "q 0 0 10 10 re W n {} {} Q\n",
            text(50.0, 550.0, "1. Left over from the last edition."),
            figure(100.0, 420.0)
        );
        let page = hidden + &text(50.0, 500.0, "1. Open the valve.");
        assert_eq!(steps(&page), [step("Open the valve.", None)]);
        assert!(boxes(&page).is_empty());
    }

    #[test]
    fn a_page_full_of_small_shapes_has_no_figures() {
        let shapes: String = (0..12)
            .flat_map(|row| (0..12).map(move |column| (row, column)))
            .map(|(row, column)| {
                let at = |n: i32| f64::from(n) * 32.0 + 5.0;
                curves(20, at(column), at(row), 26.0)
            })
            .collect();
        assert!(boxes(&shapes).is_empty());
    }

    #[rstest]
    #[case("3. Pull down the spout.", Some("Pull down the spout."))]
    #[case("12) Close it.", Some("Close it."))]
    #[case("4 .Close it.", Some("Close it."))]
    #[case("2.5 bar is too much.", None)]
    #[case("2025. A year.", None)]
    #[case("3.", None)]
    #[case("Step 3. Pull.", None)]
    fn a_step_starts_with_its_number(#[case] line: &str, #[case] expected: Option<&str>) {
        assert_eq!(step_text(line), expected);
    }
}
