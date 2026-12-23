use std::path::PathBuf;

use printpdf::{
    BuiltinFont, Mm, Op, PdfDocument, PdfFontHandle, PdfPage, PdfSaveOptions, Point, Pt, TextItem,
};
use tempfile::TempDir;

pub const FIXTURES_DIR: &str = "tests/fixtures/pdfs";
pub const BOILER: &str = "boiler_x200_manual.pdf";
pub const PUMP: &str = "pump_y50_manual.pdf";
pub const NO_TEXT: &str = "no_text_layer.pdf";

pub struct TestPdfs {
    dir: TempDir,
}

impl TestPdfs {
    pub fn generate() -> Self {
        let dir = tempfile::tempdir().expect("create a temporary directory");
        std::fs::write(dir.path().join(BOILER), Self::gen_boiler_manual()).unwrap();
        std::fs::write(dir.path().join(PUMP), Self::gen_pump_manual()).unwrap();
        std::fs::write(dir.path().join(NO_TEXT), Self::gen_no_text()).unwrap();
        TestPdfs { dir }
    }

    pub fn dir(&self) -> PathBuf {
        self.dir.path().to_path_buf()
    }
    pub fn path(&self, file_name: &str) -> PathBuf {
        self.dir.path().join(file_name)
    }

    fn gen_boiler_manual() -> Vec<u8> {
        let mut doc = PdfDocument::new("boiler_x200_manual");
        let page1 = PdfPage::new(
            Mm(210.0),
            Mm(297.0),
            vec![
                Op::SaveGraphicsState,
                Op::StartTextSection,
                Op::SetTextCursor {
                    pos: Point::new(Mm(20.0), Mm(270.0)),
                },
                Op::SetFont {
                    font: PdfFontHandle::Builtin(BuiltinFont::Helvetica),
                    size: Pt(18.0),
                },
                Op::SetLineHeight { lh: Pt(24.0) },
                Op::ShowText {
                    items: vec![TextItem::Text(
                        "WARNING: Allow unit to cool for 30 minutes before servicing.".to_string(),
                    )],
                },
            ],
        );
        let page2 = PdfPage::new(
            Mm(210.0),
            Mm(297.0),
            vec![
                Op::SaveGraphicsState,
                Op::StartTextSection,
                Op::SetTextCursor {
                    pos: Point::new(Mm(20.0), Mm(270.0)),
                },
                Op::SetFont {
                    font: PdfFontHandle::Builtin(BuiltinFont::Helvetica),
                    size: Pt(18.0),
                },
                Op::SetLineHeight { lh: Pt(24.0) },
                Op::ShowText {
                    items: vec![TextItem::Text(
                        "CAUTION: Do not use abrasive cleaners on the sensor housing.".to_string(),
                    )],
                },
                Op::EndTextSection,
                Op::RestoreGraphicsState,
            ],
        );
        doc.with_pages(vec![page1, page2])
            .save(&PdfSaveOptions::default(), &mut Vec::new())
    }

    fn gen_pump_manual() -> Vec<u8> {
        let mut doc = PdfDocument::new("pump_y50_manual");
        let page1 = PdfPage::new(
            Mm(210.0),
            Mm(297.0),
            vec![
                Op::SaveGraphicsState,
                Op::StartTextSection,
                Op::SetTextCursor {
                    pos: Point::new(Mm(20.0), Mm(270.0)),
                },
                Op::SetFont {
                    font: PdfFontHandle::Builtin(BuiltinFont::Helvetica),
                    size: Pt(18.0),
                },
                Op::SetLineHeight { lh: Pt(24.0) },
                Op::ShowText {
                    items: vec![TextItem::Text("1. Turn off water source".to_string())],
                },
                Op::AddLineBreak,
                Op::ShowText {
                    items: vec![TextItem::Text("2. Undo valve".to_string())],
                },
                Op::AddLineBreak,
                Op::ShowText {
                    items: vec![TextItem::Text("3. Install pipe".to_string())],
                },
                Op::EndTextSection,
                Op::RestoreGraphicsState,
            ],
        );
        doc.with_pages(vec![page1])
            .save(&PdfSaveOptions::default(), &mut Vec::new())
    }

    fn gen_no_text() -> Vec<u8> {
        let mut doc = PdfDocument::new("no_text_layer");
        let page1 = PdfPage::new(
            Mm(210.0),
            Mm(297.0),
            vec![
                Op::SaveGraphicsState,
                Op::StartTextSection,
                Op::AddLineBreak,
                Op::EndTextSection,
                Op::RestoreGraphicsState,
            ],
        );
        doc.with_pages(vec![page1])
            .save(&PdfSaveOptions::default(), &mut Vec::new())
    }
}

/// A PDF with one 400 x 600 point page for each of `contents`, the drawing commands as they
/// stand in a PDF (`100 100 m 200 200 l S`), for shapes that are hard to make with printpdf.
pub fn pdf_with_pages(contents: &[&str]) -> Vec<u8> {
    let kids: Vec<String> = (0..contents.len())
        .map(|page| format!("{} 0 R", 3 + 2 * page))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} >>",
            kids.join(" "),
            contents.len()
        ),
    ];
    for content in contents {
        let stream = objects.len() + 2;
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 600] /Contents {stream} 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
        ));
        objects.push(format!(
            "<< /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        ));
    }

    let mut pdf = "%PDF-1.4\n".to_owned();
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (number, object) in (1..).zip(&objects) {
        table += &format!("{:010} 00000 n \n", pdf.len());
        pdf += &format!("{number} 0 obj\n{object}\nendobj\n");
    }
    let start = pdf.len();
    pdf += &format!(
        "{table}trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n",
        objects.len() + 1
    );
    pdf.into_bytes()
}

/// One line of text, 10 points large, that starts at `x`, `y`.
pub fn text(x: f64, y: f64, line: &str) -> String {
    format!("BT /F1 10 Tf {x} {y} Td ({line}) Tj ET\n")
}

/// `count` curves side by side, together `side` points wide and high, with the lower left
/// corner at `x`, `y`: a stand-in for a drawing.
pub fn curves(count: usize, x: f64, y: f64, side: f64) -> String {
    let step = side / count as f64;
    (0..count)
        .map(|n| {
            let (left, right) = (x + step * n as f64, x + step * (n + 1) as f64);
            let top = y + side;
            format!("{left} {y} m {left} {top} {right} {top} {right} {y} c S\n")
        })
        .collect()
}
