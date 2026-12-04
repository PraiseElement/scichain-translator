"""File I/O handlers for .txt, .docx (preserving styles/italics/subscripts/tables), .pdf, .csv, and .xlsx."""

import io
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd


def read_text_file(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def write_text_file(path: Path, text: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def read_docx_paragraphs(path: Path) -> List[str]:
    from docx import Document  # type: ignore

    doc = Document(str(path))
    return [p.text for p in doc.paragraphs]


def write_docx_paragraphs(path: Path, paragraphs: List[str]):
    from docx import Document  # type: ignore

    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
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
    # Clear existing runs while keeping paragraph style
    for run in list(paragraph.runs):
        run._element.getparent().remove(run._element)

    if not style_map or not new_text:
        paragraph.add_run(new_text)
        return

    # Sort longest terms first to avoid partial matches
    styled_terms = sorted(style_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(t) for t in styled_terms))

    last_idx = 0
    for match in pattern.finditer(new_text):
        if match.start() > last_idx:
            paragraph.add_run(new_text[last_idx:match.start()])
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
) -> Tuple[bytes, dict]:
    """Translate all paragraphs and table cells in a DOCX while preserving styles & formatting."""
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
            _apply_styled_text(para, new_text, smap)

    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(data)
    return data, result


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


def write_docx_from_pages(pages: List[str], output_path: Optional[Path] = None) -> bytes:
    """Write translated PDF pages into a clean DOCX document with page breaks."""
    from docx import Document  # type: ignore

    doc = Document()
    non_empty_indices = [i for i, p in enumerate(pages) if p and p.strip()]
    for pos, page_idx in enumerate(non_empty_indices):
        for para in pages[page_idx].splitlines():
            if para.strip():
                doc.add_paragraph(para.strip())
        if pos < len(non_empty_indices) - 1:
            doc.add_page_break()

    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(data)
    return data
