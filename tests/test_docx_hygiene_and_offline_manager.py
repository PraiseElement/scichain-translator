import io
from pathlib import Path
import sys
import types
import zipfile
from docx import Document
from docx.shared import Inches
import pytest
from typer.testing import CliRunner

from scichain.cli import app
from scichain.engine.argos_backend import ArgosTranslator
from scichain.engine.mock_backend import MockTranslator
from scichain.engine.online_backend import GoogleOnlineTranslator
from scichain.io_handlers import build_academic_docx, translate_docx_in_place
from scichain.masker import ScientificMasker
from scichain.pipeline import SciChainPipeline


def test_docx_compatibility_mode_disabled_and_metadata_sanitized(tmp_path: Path):
    # 1. Fresh academic DOCX build
    built_bytes = build_academic_docx(
        "# Study Title\n\n## 1. Introduction\n\nBody text with C6H12O6.",
        author="",
        page_size="A4",
    )
    with zipfile.ZipFile(io.BytesIO(built_bytes), "r") as zf:
        settings_xml = zf.read("word/settings.xml").decode("utf-8")
    assert 'w:name="compatibilityMode"' in settings_xml
    assert 'w:val="15"' in settings_xml
    assert 'w:val="14"' not in settings_xml

    built_doc = Document(io.BytesIO(built_bytes))
    assert built_doc.core_properties.comments == ""
    assert "python-docx" not in (built_doc.core_properties.author or "").lower()
    assert "python-docx" not in (built_doc.core_properties.last_modified_by or "").lower()

    # 2. Existing DOCX started from python-docx default (w:val="14", author="python-docx")
    in_docx = tmp_path / "legacy.docx"
    raw_doc = Document()
    raw_doc.add_paragraph("Azadirachta indica — a medicinal plant — at $p < 0.05$.")
    raw_doc.save(str(in_docx))

    pipeline = SciChainPipeline(
        translator=MockTranslator(),
        masker=ScientificMasker(use_scispacy=False),
    )
    out_bytes, _ = translate_docx_in_place(
        in_docx,
        translate_texts_fn=lambda texts: pipeline.translate_batch(texts, chain=["fr"]),
        author="Dr. Jane Doe",
    )
    with zipfile.ZipFile(io.BytesIO(out_bytes), "r") as zf:
        out_settings = zf.read("word/settings.xml").decode("utf-8")
    assert 'w:val="15"' in out_settings
    assert 'w:val="14"' not in out_settings

    out_doc = Document(io.BytesIO(out_bytes))
    assert out_doc.core_properties.comments == ""
    assert out_doc.core_properties.author == "Dr. Jane Doe"
    assert out_doc.core_properties.last_modified_by == "Dr. Jane Doe"
    assert "\u2014" not in out_doc.paragraphs[0].text
    assert "$" not in out_doc.paragraphs[0].text


def test_academic_docx_structure_em_dash_markdown_and_references_hanging_indent():
    draft = (
        "# Efficacy of Botanical Extracts\n\n"
        "## 1. Introduction\n\n"
        "The **primary finding** showed *Azadirachta indica* — unlike standard controls — "
        "inhibited growth at $p < 0.05$ across 2020–2024.\n\n"
        "## References\n\n"
        "Smith, J. (2024). *Botanical inhibition assays*. Journal of Science, 12(3), 45–52.\n"
        "Doe, A. (2023). *Chemical screening methods*. Academic Press.\n"
    )
    docx_bytes = build_academic_docx(draft, author="Researcher", page_size="LETTER")
    doc = Document(io.BytesIO(docx_bytes))

    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "\u2014" not in full_text
    assert "**" not in full_text
    assert "##" not in full_text
    assert "$" not in full_text
    assert "p < 0.05" in full_text
    assert "2020-2024" in full_text

    # Headings must prevent orphaning
    heading_paras = [
        p for p in doc.paragraphs if p.style and (p.style.name.startswith("Heading") or p.style.name == "Title")
    ]
    assert len(heading_paras) >= 3
    for hp in heading_paras:
        assert hp.paragraph_format.keep_with_next is True

    # Formatted runs for bold and italic
    body_para = next(p for p in doc.paragraphs if "primary finding" in p.text)
    assert any(r.bold and "primary finding" in r.text for r in body_para.runs)
    assert any(r.italic and "Azadirachta indica" in r.text for r in body_para.runs)

    # Reference entries must have 0.5" hanging indent
    ref_paras = [p for p in doc.paragraphs if "Smith, J." in p.text or "Doe, A." in p.text]
    assert len(ref_paras) == 2
    for rp in ref_paras:
        assert rp.paragraph_format.left_indent.inches == pytest.approx(0.5)
        assert rp.paragraph_format.first_line_indent.inches == pytest.approx(-0.5)


def test_google_web_handles_large_5000_char_text(monkeypatch):
    translator = GoogleOnlineTranslator(delay_seconds=0.0, use_official_api=False, max_web_chars=1200)
    sent_payloads = []

    class _FakeResp:
        def __init__(self, q_text: str):
            self._q = q_text

        def raise_for_status(self):
            return None

        def json(self):
            return [[[self._q, self._q, None, None]]]

    def _fake_post(url, params=None, data=None, headers=None, timeout=None):
        q = data["q"]
        sent_payloads.append(q)
        return _FakeResp(q)

    monkeypatch.setattr(translator._session, "post", _fake_post)

    # 5,200+ char multi-paragraph scientific text with sentinel placeholders
    para1 = " ".join([f"Sentence {i} evaluated ZXTERM001XZ at 37 C." for i in range(1, 70)])
    para2 = " ".join([f"Control {j} used ZXTERM002XZ cleanly." for j in range(1, 65)])
    large_text = f"{para1}\n\n{para2}"
    assert len(large_text) > 5000

    out = translator.translate(large_text, "en", "fr")
    assert len(sent_payloads) >= 4
    assert all(len(p) <= 1200 for p in sent_payloads)
    # Placeholders must remain intact across every chunk
    assert out.count("ZXTERM001XZ") == large_text.count("ZXTERM001XZ")
    assert out.count("ZXTERM002XZ") == large_text.count("ZXTERM002XZ")
    assert out == large_text


def test_argos_download_languages_and_cli_command(monkeypatch):
    downloaded = []

    class _FakeInstalledPkg:
        def __init__(self, from_code, to_code):
            self.from_code = from_code
            self.to_code = to_code

    installed_store = []

    class _FakeAvailPkg:
        def __init__(self, from_code, to_code):
            self.from_code = from_code
            self.to_code = to_code

        def download(self):
            downloaded.append((self.from_code, self.to_code))
            return Path(f"{self.from_code}_{self.to_code}.argosmodel")

    available_pkgs = [
        _FakeAvailPkg("en", "fr"),
        _FakeAvailPkg("fr", "en"),
        _FakeAvailPkg("en", "de"),
        _FakeAvailPkg("de", "en"),
    ]

    fake_pkg_mod = types.ModuleType("argostranslate.package")
    fake_pkg_mod.get_installed_packages = lambda: list(installed_store)
    fake_pkg_mod.update_package_index = lambda: None
    fake_pkg_mod.get_available_packages = lambda: list(available_pkgs)

    def _install_from_path(path):
        parts = Path(path).stem.split("_")
        installed_store.append(_FakeInstalledPkg(parts[0], parts[1]))

    fake_pkg_mod.install_from_path = _install_from_path

    fake_tr_mod = types.ModuleType("argostranslate.translate")
    fake_settings_mod = types.ModuleType("argostranslate.settings")
    fake_settings_mod.package_dirs = []

    fake_root = types.ModuleType("argostranslate")
    fake_root.package = fake_pkg_mod
    fake_root.translate = fake_tr_mod
    fake_root.settings = fake_settings_mod

    monkeypatch.setitem(sys.modules, "argostranslate", fake_root)
    monkeypatch.setitem(sys.modules, "argostranslate.package", fake_pkg_mod)
    monkeypatch.setitem(sys.modules, "argostranslate.translate", fake_tr_mod)
    monkeypatch.setitem(sys.modules, "argostranslate.settings", fake_settings_mod)

    argos = ArgosTranslator(auto_install=True)
    pairs = argos.download_languages(["fr"])
    assert ("en", "fr") in pairs
    assert ("fr", "en") in pairs

    runner = CliRunner()
    res = runner.invoke(app, ["download-models", "--langs", "fr,de"])
    assert res.exit_code == 0, res.output
    assert ("en", "de") in downloaded
    assert ("de", "en") in downloaded
