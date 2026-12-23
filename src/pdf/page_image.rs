use std::io::Cursor;

use hayro::hayro_interpret::{InterpreterSettings, util::TransformExt};
use hayro::hayro_syntax::page::Page;
use hayro::hayro_syntax::{LoadPdfError, Pdf};
use hayro::kurbo::{Affine, Rect};
use hayro::vello_cpu::{
    Pixmap, RasterizerSettings, RenderContext, Resources, TargetInit, color::palette::css::WHITE,
};
use hayro::{PixmapSettings, RenderCache, RenderSettings, render, render_into};
use image::{ExtendedColorType, ImageError, ImageFormat};
use serde::Deserialize;

use super::figures::figure_box;

/// The height follows from the page's shape, so an extremely tall page would
/// otherwise need a huge image.
const MAX_HEIGHT_PX: f32 = 5000.0;

/// The largest a figure is drawn: twice as wide as it is shown, so that small labels are sharp.
const FIGURE_WIDTH_PX: f64 = 600.0;
const FIGURE_HEIGHT_PX: f64 = 900.0;

/// The only two sizes a page is drawn in, so a request cannot ask for a huge one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PageImageSize {
    /// Shown beside a step.
    Thumbnail,
    /// Shown when the thumbnail is opened.
    Enlarged,
}

impl PageImageSize {
    pub fn width_px(self) -> u16 {
        match self {
            PageImageSize::Thumbnail => 300,
            PageImageSize::Enlarged => 1400,
        }
    }
}

#[derive(thiserror::Error, Debug)]
pub enum PageImageError {
    #[error("the pdf cannot be read")]
    UnreadablePdf(#[source] LoadPdfError),
    #[error("the pdf has no page {0}")]
    NoSuchPage(usize),
    #[error("page {page} has no figure {figure}")]
    NoSuchFigure { page: usize, figure: usize },
    #[error("page {page} has a size that cannot be drawn: {width} x {height} points")]
    UnusablePageSize {
        page: usize,
        width: f32,
        height: f32,
    },
    #[error("the page image cannot be encoded")]
    Encode(#[source] ImageError),
}

/// Draws one page as a lossless WebP. `page` counts from 1, like the cited pages.
///
/// This is CPU-bound, and a damaged file may keep it busy for long: call it on a thread of
/// its own, and limit how many run at once.
pub fn page_as_webp(
    pdf: Vec<u8>,
    page: usize,
    size: PageImageSize,
) -> Result<Vec<u8>, PageImageError> {
    let pdf = Pdf::new(pdf).map_err(PageImageError::UnreadablePdf)?;
    let pdf_page = page_of(&pdf, page)?;

    let (width, height) = pdf_page.render_dimensions();
    // hayro rounds down: without the small extra the image can be 1 px too narrow.
    let scale = (f32::from(size.width_px()) + 0.01) / width;
    // Written as a range so that NaN, from a broken page box, is refused too.
    if !(1.0..=MAX_HEIGHT_PX).contains(&(height * scale)) {
        return Err(PageImageError::UnusablePageSize {
            page,
            width,
            height,
        });
    }

    let pixmap = render(
        pdf_page,
        &RenderCache::new(),
        &InterpreterSettings::default(),
        &RenderSettings::default(),
        &PixmapSettings {
            x_scale: scale,
            y_scale: scale,
            bg_color: WHITE,
        },
    );

    as_webp(&pixmap)
}

/// Draws one figure of a page as a lossless WebP: `figure` as `ManualStep` numbers them. Like
/// `page_as_webp`, this is work for a thread of its own.
pub fn figure_as_webp(pdf: Vec<u8>, page: usize, figure: usize) -> Result<Vec<u8>, PageImageError> {
    let pdf = Pdf::new(pdf).map_err(PageImageError::UnreadablePdf)?;
    let pdf_page = page_of(&pdf, page)?;
    let area = figure_box(pdf_page, figure).ok_or(PageImageError::NoSuchFigure { page, figure })?;
    as_webp(&draw_area(pdf_page, area))
}

fn page_of<'a>(pdf: &'a Pdf, page: usize) -> Result<&'a Page<'a>, PageImageError> {
    page.checked_sub(1)
        .and_then(|index| pdf.pages().get(index))
        .ok_or(PageImageError::NoSuchPage(page))
}

/// Like hayro's `render`, but only one part of the page.
fn draw_area(page: &Page<'_>, area: Rect) -> Pixmap {
    let scale = (FIGURE_WIDTH_PX / area.width()).min(FIGURE_HEIGHT_PX / area.height());
    // At most the limits above, so this fits.
    let pixels = |points: f64| (points * scale).round().max(1.0) as u16;
    let mut context = RenderContext::new(pixels(area.width()), pixels(area.height()));
    let to_pixels = Affine::scale(scale)
        * Affine::translate(-area.origin().to_vec2())
        * page.initial_transform(true).to_kurbo();
    render_into(
        page,
        &RenderCache::new(),
        &InterpreterSettings::default(),
        &RenderSettings::default(),
        &mut context,
        to_pixels,
    );
    context.flush();
    let mut pixmap = Pixmap::new(context.width(), context.height());
    context.render_with(
        &mut pixmap,
        &mut Resources::default(),
        RasterizerSettings {
            target_init: TargetInit::Clear(WHITE),
            ..Default::default()
        },
    );
    pixmap
}

fn as_webp(pixmap: &Pixmap) -> Result<Vec<u8>, PageImageError> {
    // The background is solid white, so every pixel is opaque and alpha can go.
    let rgb: Vec<u8> = pixmap
        .data_as_u8_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let mut webp = Cursor::new(Vec::new());
    image::write_buffer_with_format(
        &mut webp,
        &rgb,
        pixmap.width().into(),
        pixmap.height().into(),
        ExtendedColorType::Rgb8,
        ImageFormat::WebP,
    )
    .map_err(PageImageError::Encode)?;
    Ok(webp.into_inner())
}

#[cfg(test)]
mod tests {
    use image::RgbImage;
    use printpdf::{Mm, PdfDocument, PdfPage, PdfSaveOptions};
    use rstest::{fixture, rstest};

    use crate::pdf::gen_fixture_pdfs::{BOILER, NO_TEXT, TestPdfs, curves, pdf_with_pages};

    use super::*;

    #[fixture]
    fn pdfs() -> TestPdfs {
        TestPdfs::generate()
    }

    fn read(pdfs: &TestPdfs, name: &str) -> Vec<u8> {
        std::fs::read(pdfs.path(name)).unwrap()
    }

    fn decode(webp: &[u8]) -> RgbImage {
        image::load_from_memory_with_format(webp, ImageFormat::WebP)
            .expect("should be a valid webp")
            .into_rgb8()
    }

    fn has_dark_pixels(image: &RgbImage) -> bool {
        image.pixels().any(|pixel| pixel.0.iter().all(|c| *c < 100))
    }

    fn blank_pdf(width: Mm, height: Mm) -> Vec<u8> {
        PdfDocument::new("blank")
            .with_pages(vec![PdfPage::new(width, height, vec![])])
            .save(&PdfSaveOptions::default(), &mut Vec::new())
    }

    #[rstest]
    #[case(PageImageSize::Thumbnail, 300, 424)]
    #[case(PageImageSize::Enlarged, 1400, 1980)]
    fn a_page_has_the_asked_width_and_keeps_its_shape(
        pdfs: TestPdfs,
        #[case] size: PageImageSize,
        #[case] width: u32,
        #[case] height: u32,
    ) {
        let image = decode(&page_as_webp(read(&pdfs, BOILER), 1, size).unwrap());
        assert_eq!(image.width(), width);
        assert!(
            image.height().abs_diff(height) <= 1,
            "an A4 page should be about {height} px high, was {}",
            image.height()
        );
    }

    #[rstest]
    fn the_page_content_is_drawn_on_white(pdfs: TestPdfs) {
        let text = decode(&page_as_webp(read(&pdfs, BOILER), 1, PageImageSize::Enlarged).unwrap());
        assert!(has_dark_pixels(&text), "the text should be visible");
        assert_eq!(text.get_pixel(0, 0).0, [255, 255, 255]);

        let empty =
            decode(&page_as_webp(read(&pdfs, NO_TEXT), 1, PageImageSize::Enlarged).unwrap());
        assert!(!has_dark_pixels(&empty), "an empty page should stay white");
    }

    #[rstest]
    fn pages_count_from_one(pdfs: TestPdfs) {
        let draw = |page| page_as_webp(read(&pdfs, BOILER), page, PageImageSize::Thumbnail);
        assert_ne!(draw(1).unwrap(), draw(2).unwrap());
        for missing in [0, 3, usize::MAX] {
            assert!(
                matches!(draw(missing), Err(PageImageError::NoSuchPage(page)) if page == missing),
                "the manual has pages 1 and 2, not {missing}"
            );
        }
    }

    #[rstest]
    #[case::empty(b"".to_vec())]
    #[case::not_a_pdf(b"this is not a pdf".to_vec())]
    fn a_file_that_is_no_pdf_is_an_error(#[case] bytes: Vec<u8>) {
        let result = page_as_webp(bytes, 1, PageImageSize::Thumbnail);
        assert!(matches!(result, Err(PageImageError::UnreadablePdf(_))));
    }

    #[rstest]
    fn a_cut_off_pdf_does_not_panic(pdfs: TestPdfs) {
        let bytes = read(&pdfs, BOILER);
        for part in 1..20 {
            let cut = bytes[..bytes.len() * part / 20].to_vec();
            // hayro may still find the page, so either result is fine.
            let _ = page_as_webp(cut, 1, PageImageSize::Thumbnail);
        }
    }

    // 100 x 75 points with 3 points of space around, on a page of 400 x 600.
    #[test]
    fn a_figure_is_cut_out_of_the_page() {
        let pdf = pdf_with_pages(&[&curves(60, 100.0, 380.0, 100.0)]);
        let image = decode(&figure_as_webp(pdf.clone(), 1, 1).unwrap());
        assert_eq!(image.width(), 600);
        assert!((400..=560).contains(&image.height()), "{}", image.height());
        assert!(has_dark_pixels(&image));
        assert_eq!(image.get_pixel(0, 0).0, [255, 255, 255]);

        for missing in [0, 2, usize::MAX] {
            assert!(matches!(
                figure_as_webp(pdf.clone(), 1, missing),
                Err(PageImageError::NoSuchFigure { page: 1, figure }) if figure == missing
            ));
        }
        assert!(matches!(
            figure_as_webp(pdf, 2, 1),
            Err(PageImageError::NoSuchPage(2))
        ));
    }

    #[test]
    fn an_extremely_tall_page_is_refused() {
        let pdf = blank_pdf(Mm(100.0), Mm(3000.0));
        let result = page_as_webp(pdf, 1, PageImageSize::Thumbnail);
        assert!(matches!(
            result,
            Err(PageImageError::UnusablePageSize { page: 1, .. })
        ));
    }
}
