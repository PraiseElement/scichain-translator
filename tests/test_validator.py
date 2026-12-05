import json
from pathlib import Path
from scichain.validator import PlaceholderValidator, export_qa_report


def test_validator_repairs_localized_digits_spacing_and_html():
    validator = PlaceholderValidator()
    mapping = {"ZXTERM001XZ": "C6H12O6", "ZXTERM002XZ": "Azadirachta indica"}
    corrupted = 'The compound <span translate="no">zxterm ٠٠١ xz</span> reacted with ZXTERM００２XZ.'
    report = validator.validate(corrupted, mapping)

    assert report.is_valid is True
    assert report.repairs_made == 2
    assert "ZXTERM001XZ" in report.repaired_text
    assert "ZXTERM002XZ" in report.repaired_text
    assert "<span" not in report.repaired_text

    # Also repair doubled characters inside sentinel (e.g. from zh->en CTranslate2 decoding)
    doubled = validator.validate("Compared to ZXTERRM001XZ and zxtermm 002 xz.", mapping)
    assert doubled.is_valid is True
    assert doubled.repairs_made == 2
    assert "ZXTERM001XZ" in doubled.repaired_text
    assert "ZXTERM002XZ" in doubled.repaired_text


def test_validator_flags_missing_and_duplicate_tokens():
    validator = PlaceholderValidator()
    mapping = {"ZXTERM001XZ": "C6H12O6", "ZXTERM002XZ": "H2SO4"}
    report = validator.validate("ZXTERM001XZ and ZXTERM001XZ only.", mapping)

    assert report.is_valid is False
    assert report.missing_tokens == ["ZXTERM002XZ"]
    assert report.duplicate_tokens == ["ZXTERM001XZ"]


def test_semantic_qa_negation_drift_and_similarity():
    validator = PlaceholderValidator()
    qa_drift = validator.check_semantic_qa(
        "The extract did not inhibit bacterial growth.",
        "The extract inhibited bacterial growth.",
    )
    assert qa_drift.negation_mismatch is True
    assert qa_drift.source_negation_count == 1
    assert qa_drift.final_negation_count == 0
    assert qa_drift.notes

    qa_low = validator.check_semantic_qa(
        "Azadirachta indica leaf extract inhibited Mycobacterium tuberculosis.",
        "Completely unrelated weather forecast tomorrow.",
        min_similarity=0.35,
    )
    assert qa_low.low_similarity_flag is True
    assert qa_low.similarity_score < 0.35


def test_export_qa_report(tmp_path: Path):
    out = tmp_path / "qa" / "report.json"
    export_qa_report({"parity_pass_rate_pct": 100.0, "total_rows": 10}, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["parity_pass_rate_pct"] == 100.0
