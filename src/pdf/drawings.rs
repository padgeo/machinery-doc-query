//! Whether a page has a drawing worth showing. The drawings in manuals are mostly vector
//! graphics, not embedded images, and so are icons, table lines and lettering. What sets a
//! drawing apart is size: many curves, or an image, close together over an area that is larger
//! than an icon.
//!
//! Tried on the 104 pages of three manuals that clearly have a drawing or clearly have none:
//! right on 101. A QR code counts as a drawing, and a very small drawing is missed.

use hayro::hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, SoftMask, font::GlyphRun, interpret_page,
    util::TransformExt,
};
use hayro::hayro_syntax::{LoadPdfError, Pdf, page::Page};
use hayro::kurbo::{BezPath, PathEl, Rect, Shape};

use super::figures::{ManualStep, manual_steps};

/// A drawing is at least this wide and high, in points: about 18 mm.
const MIN_SIDE: f64 = 50.0;

/// A drawing has at least this many curves. Frames and table cells have none or a few.
pub(super) const MIN_CURVES: f64 = 40.0;

/// Parts closer together than about this many points belong to the same drawing.
const CELL: f64 = 5.0;

/// The most cells along one side, so that a huge page does not need a huge grid.
const MAX_CELLS: f64 = 400.0;

/// A page with a drawing.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawnPage {
    /// Counts from 1.
    pub number: usize,
    /// The numbered steps on it, to find the figure of one step.
    pub steps: Vec<ManualStep>,
}

/// The pages among `pages` that have a drawing. They count from 1; a page the PDF does not
/// have is left out.
///
/// A few milliseconds per page, but like drawing a page it can take long for a damaged file.
pub fn pages_with_drawings(pdf: Vec<u8>, pages: &[usize]) -> Result<Vec<DrawnPage>, LoadPdfError> {
    let pdf = Pdf::new(pdf)?;
    Ok(pages
        .iter()
        .filter_map(|&number| {
            let page = pdf.pages().get(number.checked_sub(1)?)?;
            let steps = manual_steps(page);
            // Small pieces that make one figure together are no drawing on their own.
            let drawn = has_drawing(page) || steps.iter().any(|step| step.figure.is_some());
            drawn.then_some(DrawnPage { number, steps })
        })
        .collect())
}

fn has_drawing(page: &Page<'_>) -> bool {
    let (width, height) = page.render_dimensions();
    let page_area = Rect::new(0.0, 0.0, width.into(), height.into());
    let cache = InterpreterCache::new();
    let mut context = Context::new(
        page.initial_transform(true).to_kurbo(),
        page_area,
        &cache,
        page.xref(),
        InterpreterSettings::default(),
    );
    let mut parts = Parts::default();
    interpret_page(page, &mut context, &mut parts);
    clusters(&parts.0, page_area).iter().any(|(area, curves)| {
        area.width() >= MIN_SIDE && area.height() >= MIN_SIDE && *curves >= MIN_CURVES
    })
}

/// Where the page has curves or an image, and how many curves: what `hayro` would draw,
/// noted down instead of drawn. Text is not part of it.
#[derive(Default)]
struct Parts(Vec<(Rect, f64)>);

impl<'a> Device<'a> for Parts {
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, _: &DrawMode) {
        let curves = curves_in(path);
        if curves > 0.0 {
            let area = props.transform.transform_rect_bbox(path.bounding_box());
            self.0.push((area, curves));
        }
    }

    // An image needs no curves to be a drawing, only the size of one.
    fn draw_image(&mut self, image: Image<'a, '_>, props: ImageDrawProps<'a>) {
        let pixels = Rect::new(0.0, 0.0, image.width().into(), image.height().into());
        let area = props.transform.transform_rect_bbox(pixels);
        self.0.push((area, f64::INFINITY));
    }

    fn draw_glyph_run(&mut self, _: &GlyphRun<'_, 'a>, _: DrawProps<'a>, _: &DrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}

pub(super) fn curves_in(path: &BezPath) -> f64 {
    path.elements()
        .iter()
        .filter(|part| matches!(part, PathEl::CurveTo(..) | PathEl::QuadTo(..)))
        .count() as f64
}

/// Marks the cells of a coarse grid that the parts with curves cover. Each group of neighbouring
/// cells is a cluster: its area, and how many curves it holds.
pub(super) fn clusters(parts: &[(Rect, f64)], page: Rect) -> Vec<(Rect, f64)> {
    let cell = CELL.max(page.width().max(page.height()) / MAX_CELLS);
    let columns = (page.width() / cell) as usize + 1;
    let rows = (page.height() / cell) as usize + 1;
    let mut grid = vec![0.0; columns * rows];
    for (area, curves) in parts {
        let seen = area.intersect(page);
        // Something as large as half the page is its background or a frame around it.
        let background = seen.area() > page.area() / 2.0;
        // `intersect` gives an empty area at the edge for a part that is not on the page.
        let outside =
            area.x1 < page.x0 || area.y1 < page.y0 || area.x0 > page.x1 || area.y0 > page.y1;
        if background || outside || !seen.is_finite() {
            continue;
        }
        let (left, right) = ((seen.x0 / cell) as usize, (seen.x1 / cell) as usize);
        let (top, bottom) = ((seen.y0 / cell) as usize, (seen.y1 / cell) as usize);
        let share = curves / ((right - left + 1) * (bottom - top + 1)) as f64;
        for row in top..=bottom.min(rows - 1) {
            for column in left..=right.min(columns - 1) {
                grid[row * columns + column] += share;
            }
        }
    }

    let mut clusters = Vec::new();
    for start in 0..grid.len() {
        if grid[start] == 0.0 {
            continue;
        }
        let mut curves = std::mem::take(&mut grid[start]);
        let (mut left, mut right) = (start % columns, start % columns);
        let (mut top, mut bottom) = (start / columns, start / columns);
        let mut to_visit = vec![start];
        while let Some(at) = to_visit.pop() {
            let (row, column) = (at / columns, at % columns);
            (left, right) = (left.min(column), right.max(column));
            (top, bottom) = (top.min(row), bottom.max(row));
            for row in row.saturating_sub(1)..=(row + 1).min(rows - 1) {
                for column in column.saturating_sub(1)..=(column + 1).min(columns - 1) {
                    let next = row * columns + column;
                    if grid[next] != 0.0 {
                        curves += std::mem::take(&mut grid[next]);
                        to_visit.push(next);
                    }
                }
            }
        }
        let edge = |cells: usize| cells as f64 * cell;
        let area = Rect::new(edge(left), edge(top), edge(right + 1), edge(bottom + 1));
        // The shares of one curve can add up to a hair less than one.
        clusters.push((area, curves + 0.001));
    }
    clusters
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::pdf::gen_fixture_pdfs::{BOILER, TestPdfs, curves, pdf_with_pages};

    use super::*;

    fn has_drawing(content: &str) -> bool {
        !pages_with_drawings(pdf_with_pages(&[content]), &[1])
            .unwrap()
            .is_empty()
    }

    // An image of one grey pixel, `side` points wide and high.
    fn image(side: f64) -> String {
        format!("q {side} 0 0 {side} 100 100 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \u{7f} EI Q")
    }

    // The curves reach 3/4 of the height they are given: 80 points makes 60.
    #[rstest]
    #[case::a_drawing(curves(60, 100.0, 100.0, 80.0))]
    #[case::two_halves_close_together(
        curves(25, 100.0, 100.0, 80.0) + &curves(25, 182.0, 100.0, 80.0)
    )]
    #[case::partly_off_the_page(curves(60, 300.0, 100.0, 120.0))]
    #[case::an_image(image(80.0))]
    fn a_large_figure_is_a_drawing(#[case] content: String) {
        assert!(has_drawing(&content));
    }

    #[rstest]
    #[case::nothing(String::new())]
    #[case::an_icon(curves(60, 100.0, 100.0, 30.0))]
    #[case::icons_far_apart(
        curves(60, 100.0, 100.0, 30.0) + &curves(60, 200.0, 100.0, 30.0)
    )]
    #[case::a_small_image(image(30.0))]
    #[case::table_lines((0..100).map(|n| format!("50 {} m 350 {0} l S\n", 100 + n)).collect())]
    #[case::a_frame_with_round_corners(curves(4, 100.0, 100.0, 80.0))]
    #[case::a_background(
        (0..60).map(|_| "0 0 m 0 800 400 800 400 0 c f\n").collect()
    )]
    #[case::off_the_page(curves(60, 500.0, 100.0, 80.0))]
    fn icons_tables_and_backgrounds_are_not(#[case] content: String) {
        assert!(!has_drawing(&content));
    }

    #[test]
    fn only_the_asked_pages_are_named_and_a_missing_one_is_left_out() {
        let drawing = curves(60, 100.0, 100.0, 80.0);
        let pdf = pdf_with_pages(&[&drawing, "", &drawing, &drawing]);
        let found = pages_with_drawings(pdf, &[0, 1, 2, 4, 5, usize::MAX]).unwrap();
        let numbers: Vec<usize> = found.iter().map(|page| page.number).collect();
        assert_eq!(numbers, [1, 4]);
    }

    #[test]
    fn text_is_not_a_drawing() {
        let pdf = std::fs::read(TestPdfs::generate().path(BOILER)).unwrap();
        assert!(pages_with_drawings(pdf, &[1, 2]).unwrap().is_empty());
    }

    #[test]
    fn a_file_that_is_no_pdf_is_an_error() {
        assert!(pages_with_drawings(b"not a pdf".to_vec(), &[1]).is_err());
    }
}
