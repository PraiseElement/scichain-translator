import json
from pathlib import Path
from docx import Document
import pandas as pd
from typer.testing import CliRunner

from scichain.chunker import chunk_text, split_sentences
from scichain.cli import app
from scichain.engine.mock_backend import MockTranslator
from scichain.io_handlers import dataframe_to_excel_bytes, read_tabular, translate_docx_in_place
from scichain.masker import ScientificMasker
from scichain.pipeline import SciChainPipeline


def test_chunker_preserves_scientific_abbreviations():
    text = (
        "M. tuberculosis was inhibited (Smith et al., 2024; Fig. 2). "
        "At p < 0.05, C6H12O6 showed no effect."
    )
    sents = split_sentences(text)
    assert len(sents) == 2
    assert sents[0].startswith("M. tuberculosis")
    assert "Smith et al., 2024; Fig. 2" in sents[0]
    assert "0.05" in sents[1]

    chunks = chunk_text(text, max_chars=3500)
    assert len(chunks) == 1


def test_docx_style_and_table_preservation(tmp_path: Path):
    in_docx = tmp_path / "input.docx"
    out_docx = tmp_path / "output.docx"

    doc = Document()
    p = doc.add_paragraph()
    p.add_run("Extract of ")
    r_ital = p.add_run("Azadirachta indica")
    r_ital.italic = True
    p.add_run(" with C6H12O6.")

    table = doc.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Table cell with 18F-FDG at 37 °C."
    doc.save(str(in_docx))

    pipeline = SciChainPipeline(
        translator=MockTranslator(),
        masker=ScientificMasker(use_scispacy=False),
    )
    _, res = translate_docx_in_place(
        in_docx,
        translate_texts_fn=lambda texts: pipeline.translate_batch(texts, chain=["fr", "de"]),
        output_path=out_docx,
    )
    assert out_docx.exists()
    assert res["qa_summary"]["parity_pass_rate_pct"] == 100.0

    out_doc = Document(str(out_docx))
    assert "Azadirachta indica" in out_doc.paragraphs[0].text
    assert any(r.italic and "Azadirachta indica" in r.text for r in out_doc.paragraphs[0].runs)
    assert "18F-FDG" in out_doc.tables[0].cell(0, 0).text


def test_cli_inspect_translate_and_batch_xlsx(tmp_path: Path):
    runner = CliRunner()

    # 1. inspect command
    res_insp = runner.invoke(
        app,
        [
            "inspect",
            "Azadirachta indica at 100 mg/kg with C6H12O6.",
            "--chain",
            "fr,de",
            "--backend",
            "mock",
        ],
    )
    assert res_insp.exit_code == 0, res_insp.output
    assert "EN -> FR -> DE -> EN" in res_insp.output

    # 2. translate command with QA report export
    qa_path = tmp_path / "single_qa.json"
    res_tr = runner.invoke(
        app,
        [
            "translate",
            "M. tuberculosis and C6H12O6 at 37 °C.",
            "--chain",
            "fr,es",
            "--backend",
            "mock",
            "--show-hops",
            "--qa-report",
            str(qa_path),
        ],
    )
    assert res_tr.exit_code == 0, res_tr.output
    assert qa_path.exists()
    assert json.loads(qa_path.read_text(encoding="utf-8"))["flagged"] is False

    # 3. batch CSV -> XLSX with hop columns, checkpoint, and QA report
    in_csv = tmp_path / "data.csv"
    out_xlsx = tmp_path / "out.xlsx"
    ckpt_db = tmp_path / "cli_ckpt.db"
    batch_qa = tmp_path / "batch_qa.json"
    pd.DataFrame(
        {"id": [1, 2], "abstract": ["C6H12O6 at 37 °C.", "Azadirachta indica (p < 0.05)."]}
    ).to_csv(in_csv, index=False)

    res_batch = runner.invoke(
        app,
        [
            "batch",
            str(in_csv),
            str(out_xlsx),
            "--column",
            "abstract",
            "--chain",
            "fr,de",
            "--backend",
            "mock",
            "--checkpoint",
            str(ckpt_db),
            "--include-hops",
            "--qa-report",
            str(batch_qa),
        ],
    )
    assert res_batch.exit_code == 0, res_batch.output
    assert out_xlsx.exists()
    assert batch_qa.exists()

    out_df = read_tabular(out_xlsx)
    assert "abstract_scichain" in out_df.columns
    assert "hop_1_en_to_fr" in out_df.columns
    assert "scichain_negation_drift" in out_df.columns
    assert len(dataframe_to_excel_bytes(out_df)) > 0


def test_pdf_batch_to_docx_and_txt(tmp_path: Path, monkeypatch):
    import sys
    import types

    class _FakePage:
        def __init__(self, text: str):
            self._text = text

        def extract_text(self):
            return self._text

    class _FakePdfReader:
        def __init__(self, _src):
            self.pages = [
                _FakePage("Page 1: Azadirachta indica extract (100 mg/kg) with C6H12O6."),
                _FakePage("Page 2: Mycobacterium tuberculosis inhibited at 37 °C (p < 0.05)."),
            ]

    fake_pypdf = types.ModuleType("pypdf")
    fake_pypdf.PdfReader = _FakePdfReader
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    in_pdf = tmp_path / "paper.pdf"
    in_pdf.write_bytes(b"%PDF-1.4 dummy")
    out_docx = tmp_path / "paper_out.docx"
    out_txt = tmp_path / "paper_out.txt"

    runner = CliRunner()
    res_docx = runner.invoke(
        app,
        ["batch", str(in_pdf), str(out_docx), "--chain", "fr,de", "--backend", "mock"],
    )
    assert res_docx.exit_code == 0, res_docx.output
    assert out_docx.exists()
    doc = Document(str(out_docx))
    full_docx_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Azadirachta indica" in full_docx_text
    assert "Mycobacterium tuberculosis" in full_docx_text

    res_txt = runner.invoke(
        app,
        ["batch", str(in_pdf), str(out_txt), "--chain", "fr", "--backend", "mock"],
    )
    assert res_txt.exit_code == 0, res_txt.output
    assert "C6H12O6" in out_txt.read_text(encoding="utf-8")


def test_streamlit_hot_reload_evicts_stale_scichain_modules(monkeypatch):
    import importlib
    import sys
    import types

    monkeypatch.setenv("_SCICHAIN_SKIP_AUTORUN", "1")
    stale_io = types.ModuleType("scichain.io_handlers")
    monkeypatch.setitem(sys.modules, "scichain.io_handlers", stale_io)
    if hasattr(sys, "_scichain_mtime_snapshot"):
        monkeypatch.delattr(sys, "_scichain_mtime_snapshot", raising=False)

    root_str = str(Path(__file__).resolve().parents[1])
    if root_str not in sys.path:
        monkeypatch.syspath_prepend(root_str)

    import streamlit_app

    importlib.reload(streamlit_app)
    assert "scichain.io_handlers" not in sys.modules

    from scichain.io_handlers import build_academic_docx

    assert callable(build_academic_docx)
