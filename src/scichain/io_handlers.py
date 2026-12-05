"""File I/O handlers for .txt, .docx (Stage 8B academic hygiene), .pdf, .csv, and .xlsx."""

import io
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd


_CANONICAL_SECTION_RE = re.compile(
    r"^(?:abstract|introduction|background|literature\s+review|methodology|methods|"
    r"materials\s+and\s+methods|results|results\s+and\s+discussion|discussion|"
    r"conclusion|conclusions|recommendations|acknowledgements|acknowledgments|"
    r"references|reference\s+list|bibliography|works\s+cited|appendix(?:\s+[A-Z0-9]+)?)$",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+[A-Z][^\n]{2,85}$")
_REFERENCES_HEADING_RE = re.compile(
    r"^(?:\d+\.?\s+)?(?:references|reference\s+list|bibliography|works\s+cited)$",
    re.IGNORECASE,
)
_MD_INLINE_RE = re.compile(r"(\*\*\*[^*\n]+?\*\*\*|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*)")


def sanitize_academic_text(text: str) -> str:
    """Enforce Global Rule 6 hygiene: eliminate em dashes (U+2014) and leaked $...$ LaTeX delimiters."""
    if not text:
        return text

    # Convert alphanumeric or numeric en/em-dash ranges (e.g. 2020–2024, INH–NAD) to ASCII hyphens
    cleaned = re.sub(r"(?<=[A-Za-z0-9])\u2013(?=[A-Za-z0-9])", "-", text)
    cleaned = re.sub(r"(?<=\d)\s*[\u2013\u2014]\s*(?=\d)", "-", cleaned)

    # Replace spaced/clause em dashes and spaced en dashes with commas
    cleaned = re.sub(r"\s*\u2014\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+\u2013\s+", ", ", cleaned)
    cleaned = re.sub(r"([,;:(])\s*,\s*", r"\1 ", cleaned)

    # Strip leaked inline LaTeX delimiters ($p < 0.05$ -> p < 0.05) while keeping currency ($100)
    cleaned = re.sub(
        r"(?<!\\)\$(?!\d+(?:\.\d+)?\b)([^$\n]{1,100}?)(?<!\\)\$",
        r"\1",
        cleaned,
    )

    # Collapse repeated horizontal whitespace without touching newlines
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


def _add_markdown_runs(paragraph, text: str):
    """Parse ***bolditalic***, **bold**, and *italic* inline markers into native Word runs."""
    if not text:
        return
    last_idx = 0
    for m in _MD_INLINE_RE.finditer(text):
        if m.start() > last_idx:
            paragraph.add_run(text[last_idx : m.start()])
        token = m.group(0)
        if token.startswith("***") and token.endswith("***"):
            run = paragraph.add_run(token[3:-3])
            run.bold = True
            run.italic = True
        elif token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        last_idx = m.end()
    if last_idx < len(text):
        paragraph.add_run(text[last_idx:])


def _add_page_number_footer(section):
    """Insert a centered Word PAGE field into the section footer."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH  # type: ignore
    from docx.oxml import OxmlElement  # type: ignore
    from docx.oxml.ns import qn  # type: ignore

    footer = section.footer
    para = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in list(para.runs):
        run._element.getparent().remove(run._element)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    para._p.append(fld)


def enforce_docx_hygiene(
    doc,
    title: str = "",
    author: str = "",
    subject: str = "",
) -> None:
    """Enforce Stage 8B hygiene: disable Compatibility Mode (w:val=15), sanitize metadata & layout."""
    from docx.oxml import OxmlElement  # type: ignore
    from docx.oxml.ns import qn  # type: ignore
    from docx.shared import Inches  # type: ignore

    # 1. Disable Compatibility Mode (force Word 2013+ / 365 mode w:val="15")
    settings_el = doc.settings.element
    compat = settings_el.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings_el.append(compat)
    for child in list(compat.findall(qn("w:compatSetting"))):
        if child.get(qn("w:name")) == "compatibilityMode":
            compat.remove(child)
    cs = OxmlElement("w:compatSetting")
    cs.set(qn("w:name"), "compatibilityMode")
    cs.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
    cs.set(qn("w:val"), "15")
    compat.append(cs)

    # 2. Sanitize Core Metadata (docProps/core.xml)
    cp = doc.core_properties
    cp.comments = ""
    if author:
        cp.author = author
        cp.last_modified_by = author
    else:
        if (cp.author or "").strip().lower() == "python-docx":
            cp.author = ""
        if (cp.last_modified_by or "").strip().lower() == "python-docx":
            cp.last_modified_by = ""
    if title:
        cp.title = title
    elif (cp.title or "").strip().lower() in {"word document", "python-docx"}:
        cp.title = ""
    cp.subject = subject or ""

    # 3. Prevent orphaned headings & enforce 0.5" hanging indents on References
    in_references = False
    for para in doc.paragraphs:
        style_name = (para.style.name if para.style else "") or ""
        clean_heading_txt = para.text.strip().rstrip(":")
        is_heading = style_name.startswith("Heading") or style_name == "Title"

        if is_heading:
            para.paragraph_format.keep_with_next = True
            para.paragraph_format.keep_together = True
            in_references = bool(_REFERENCES_HEADING_RE.match(clean_heading_txt))
        elif _REFERENCES_HEADING_RE.match(clean_heading_txt):
            try:
                para.style = doc.styles["Heading 1"]
            except Exception:
                pass
            para.paragraph_format.keep_with_next = True
            para.paragraph_format.keep_together = True
            in_references = True
        elif in_references and para.text.strip():
            para.paragraph_format.left_indent = Inches(0.5)
            para.paragraph_format.first_line_indent = Inches(-0.5)

    for table in doc.tables:
        table.autofit = True


def read_text_file(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def write_text_file(path: Path, text: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def read_docx_paragraphs(path: Path) -> List[str]:
    from docx import Document  # type: ignore

    doc = Document(str(path))
    return [p.text for p in doc.paragraphs]


def write_docx_paragraphs(
    path: Path,
    paragraphs: List[str],
    title: str = "",
    author: str = "",
):
    from docx import Document  # type: ignore

    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(sanitize_academic_text(p))
    enforce_docx_hygiene(doc, title=title, author=author)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))


def _extract_run_styles(paragraph) -> Dict[str, Dict[str, bool]]:
    """Record italic/subscript/superscript formatting for substrings in original DOCX runs."""
    style_map: Dict[str, Dict[str, bool]] = {}
    for run in paragraph.runs:
        txt = run.text.strip()
        if not txt:
            continue
        is_italic = bool(run.italic)
        is_sub = bool(run.font.subscript)
        is_sup = bool(run.font.superscript)
        if is_italic or is_sub or is_sup:
            style_map[txt] = {
                "italic": is_italic,
                "subscript": is_sub,
                "superscript": is_sup,
            }
    return style_map


def _apply_styled_text(paragraph, new_text: str, style_map: Dict[str, Dict[str, bool]]):
    """Replace paragraph text while re-applying recorded italic/subscript/superscript runs."""
    for run in list(paragraph.runs):
        run._element.getparent().remove(run._element)

    if not style_map or not new_text:
        paragraph.add_run(new_text)
        return

    styled_terms = sorted(style_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(t) for t in styled_terms))

    last_idx = 0
    for match in pattern.finditer(new_text):
        if match.start() > last_idx:
            paragraph.add_run(new_text[last_idx : match.start()])
        term = match.group(0)
        run = paragraph.add_run(term)
        st = style_map[term]
        if st.get("italic"):
            run.italic = True
        if st.get("subscript"):
            run.font.subscript = True
        if st.get("superscript"):
            run.font.superscript = True
        last_idx = match.end()

    if last_idx < len(new_text):
        paragraph.add_run(new_text[last_idx:])


def translate_docx_in_place(
    source: Union[Path, bytes],
    translate_texts_fn,
    output_path: Optional[Path] = None,
    title: str = "",
    author: str = "",
) -> Tuple[bytes, dict]:
    """Translate all paragraphs and table cells in a DOCX while preserving styles & Stage 8B hygiene."""
    from docx import Document  # type: ignore

    doc = Document(io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) else Document(str(source))

    targets = []
    style_maps = []
    texts: List[str] = []

    for para in doc.paragraphs:
        targets.append(para)
        style_maps.append(_extract_run_styles(para))
        texts.append(para.text)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    targets.append(para)
                    style_maps.append(_extract_run_styles(para))
                    texts.append(para.text)

    result = translate_texts_fn(texts)
    translated_texts = result["outputs"]

    for para, new_text, smap in zip(targets, translated_texts, style_maps):
        if para.text.strip():
            _apply_styled_text(para, sanitize_academic_text(new_text), smap)

    enforce_docx_hygiene(doc, title=title, author=author)

    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(data)
    return data, result


def build_academic_docx(
    text: str,
    title: str = "",
    author: str = "",
    page_size: str = "A4",
    font_name: str = "Times New Roman",
    font_size_pt: int = 12,
    line_spacing: float = 1.5,
    output_path: Optional[Path] = None,
) -> bytes:
    """Build a native Word 2013+ academic .docx following Stage 8B structure & hygiene rules."""
    from docx import Document  # type: ignore
    from docx.shared import Inches, Mm, Pt, RGBColor  # type: ignore

    doc = Document()
    black = RGBColor(0, 0, 0)

    # Page dimensions & 1-inch margins + footer page numbers
    for section in doc.sections:
        if page_size.upper() == "LETTER":
            section.page_width = Inches(8.5)
            section.page_height = Inches(11.0)
        else:
            section.page_width = Mm(210)
            section.page_height = Mm(297)
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        _add_page_number_footer(section)

    # Base academic typography
    normal_style = doc.styles["Normal"]
    normal_style.font.name = font_name
    normal_style.font.size = Pt(font_size_pt)
    normal_style.font.color.rgb = black
    normal_style.paragraph_format.line_spacing = line_spacing
    normal_style.paragraph_format.space_after = Pt(6)

    for style_name, size_pt, bold in [
        ("Title", font_size_pt + 4, True),
        ("Heading 1", font_size_pt + 2, True),
        ("Heading 2", font_size_pt + 1, True),
        ("Heading 3", font_size_pt, True),
    ]:
        if style_name in doc.styles:
            st = doc.styles[style_name]
            st.font.name = font_name
            st.font.size = Pt(size_pt)
            st.font.bold = bold
            st.font.color.rgb = black
            st.paragraph_format.keep_with_next = True
            st.paragraph_format.keep_together = True
            st.paragraph_format.space_before = Pt(12)
            st.paragraph_format.space_after = Pt(6)

    has_title = False
    in_references = False

    for raw_line in text.splitlines():
        line = sanitize_academic_text(raw_line.strip())
        if not line:
            continue

        if line.startswith("#### "):
            heading_txt = line[5:].strip()
            p = doc.add_heading("", level=3)
            _add_markdown_runs(p, heading_txt)
            in_references = False
        elif line.startswith("### "):
            heading_txt = line[4:].strip()
            p = doc.add_heading("", level=2)
            _add_markdown_runs(p, heading_txt)
            in_references = bool(_REFERENCES_HEADING_RE.match(heading_txt.rstrip(":")))
        elif line.startswith("## "):
            heading_txt = line[3:].strip()
            p = doc.add_heading("", level=1)
            _add_markdown_runs(p, heading_txt)
            in_references = bool(_REFERENCES_HEADING_RE.match(heading_txt.rstrip(":")))
        elif line.startswith("# "):
            heading_txt = line[2:].strip()
            if not has_title:
                p = doc.add_paragraph(style="Title")
                _add_markdown_runs(p, heading_txt)
                has_title = True
                if not title:
                    title = re.sub(r"[*_]", "", heading_txt)
                in_references = False
            else:
                p = doc.add_heading("", level=1)
                _add_markdown_runs(p, heading_txt)
                in_references = bool(_REFERENCES_HEADING_RE.match(heading_txt.rstrip(":")))
        elif _CANONICAL_SECTION_RE.match(line.rstrip(":")):
            p = doc.add_heading("", level=1)
            _add_markdown_runs(p, line)
            in_references = bool(_REFERENCES_HEADING_RE.match(line.rstrip(":")))
        elif (
            len(line) <= 90
            and not line.endswith(".")
            and _NUMBERED_HEADING_RE.match(line)
        ):
            m = _NUMBERED_HEADING_RE.match(line)
            depth = m.group(1).count(".") + 1 if m else 1
            level = min(3, max(1, depth))
            p = doc.add_heading("", level=level)
            _add_markdown_runs(p, line)
            in_references = bool(_REFERENCES_HEADING_RE.match(line.rstrip(":")))
        elif (line.startswith("- ") or line.startswith("* ")) and not in_references:
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.line_spacing = line_spacing
            p.paragraph_format.space_after = Pt(4)
            _add_markdown_runs(p, line[2:].strip())
        else:
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = line_spacing
            p.paragraph_format.space_after = Pt(6)
            _add_markdown_runs(p, line)

    enforce_docx_hygiene(doc, title=title, author=author)

    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(data)
    return data


def read_tabular(path: Path) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported tabular format: {ext}")


def write_tabular(df: pd.DataFrame, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext == ".xlsx":
        df.to_excel(path, index=False)
    else:
        raise ValueError(f"Unsupported output tabular format: {ext}")


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


def read_pdf_pages(source: Union[Path, bytes]) -> List[str]:
    """Extract text page-by-page from a PDF file path or raw bytes."""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required for PDF support. Run: pip install pypdf"
        ) from exc

    reader = PdfReader(io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) else PdfReader(str(source))
    pages: List[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        pages.append(extracted.strip())
    return pages


def read_pdf_text(source: Union[Path, bytes]) -> str:
    """Extract full text from a PDF, separating pages with blank lines."""
    pages = [p for p in read_pdf_pages(source) if p]
    return "\n\n".join(pages)


def write_docx_from_pages(
    pages: List[str],
    output_path: Optional[Path] = None,
    title: str = "",
    author: str = "",
) -> bytes:
    """Write translated PDF pages into a clean native DOCX document with page breaks."""
    from docx import Document  # type: ignore

    doc = Document()
    non_empty_indices = [i for i, p in enumerate(pages) if p and p.strip()]
    for pos, page_idx in enumerate(non_empty_indices):
        for para in pages[page_idx].splitlines():
            cleaned = sanitize_academic_text(para.strip())
            if cleaned:
                p = doc.add_paragraph()
                _add_markdown_runs(p, cleaned)
        if pos < len(non_empty_indices) - 1:
            doc.add_page_break()

    enforce_docx_hygiene(doc, title=title, author=author)

    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(data)
    return data
