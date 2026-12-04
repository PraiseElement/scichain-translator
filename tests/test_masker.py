from pathlib import Path
from scichain.masker import ScientificMasker


def test_mask_and_unmask_scientific_entities():
    text = (
        "Extract of Azadirachta indica (100 mg/kg) inhibited Mycobacterium tuberculosis "
        "(p < 0.05) using C6H12O6 and 2-acetoxybenzoic acid (Smith et al., 2024). "
        "Tracer 18F-FDG was incubated at 37 °C."
    )
    masker = ScientificMasker(use_scispacy=False)
    res = masker.mask(text)

    originals = {e.original for e in res.entities}
    assert "Azadirachta indica" in originals
    assert "Mycobacterium tuberculosis" in originals
    assert "C6H12O6" in originals
    assert "18F-FDG" in originals
    assert "2-acetoxybenzoic acid" in originals
    assert "(Smith et al., 2024)" in originals
    assert "100 mg/kg" in originals
    assert "37 °C" in originals

    for term in ["Azadirachta indica", "Mycobacterium tuberculosis", "C6H12O6", "18F-FDG"]:
        assert term not in res.masked_text

    restored = masker.unmask(res.masked_text, res.mapping)
    assert restored == text


def test_custom_dnt_glossary_txt_and_csv(tmp_path: Path):
    csv_file = tmp_path / "dnt.csv"
    csv_file.write_text("term,notes\nSimvastatin,statin\n6GU2,pdb id\n", encoding="utf-8")

    masker = ScientificMasker(dnt_file=csv_file, use_scispacy=False)
    res = masker.mask("Simvastatin docked cleanly into 6GU2.")
    assert "Simvastatin" not in res.masked_text
    assert "6GU2" not in res.masked_text
    assert masker.unmask(res.masked_text, res.mapping) == "Simvastatin docked cleanly into 6GU2."


def test_html_tag_wrapping_and_unmask():
    masker = ScientificMasker(use_scispacy=False)
    text = "Glucose C6H12O6 reacted with NaCl."
    res = masker.mask(text, use_html_tags=True)
    assert '<span translate="no">ZXTERM001XZ</span>' in res.masked_text
    assert masker.unmask(res.masked_text, res.mapping) == text


def test_cjk_spacing_restoration():
    masker = ScientificMasker(use_scispacy=False)
    mapping = {"ZXTERM001XZ": "C6H12O6"}
    # Simulate CJK hop stripping spaces around sentinel
    cjk_glued = "化合物ZXTERM001XZの濃度"
    unmasked = masker.unmask(cjk_glued, mapping)
    assert unmasked == "化合物 C6H12O6 の濃度"


def test_render_highlighted_html():
    masker = ScientificMasker(use_scispacy=False)
    text = "C6H12O6 at 37 °C."
    res = masker.mask(text)
    rendered = masker.render_highlighted_html(text, res.entities)
    assert "C6H12O6" in rendered
    assert "CHEMICAL_FORMULA" in rendered
    assert "MEASUREMENT" in rendered
