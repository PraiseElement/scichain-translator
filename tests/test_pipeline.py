from pathlib import Path
import pytest

from scichain.engine.argos_backend import ArgosTranslator
from scichain.engine.base import BaseTranslator
from scichain.engine.mock_backend import MockTranslator
from scichain.engine.nllb_backend import NLLBOfflineTranslator
from scichain.engine.online_backend import DeepLOnlineTranslator
from scichain.languages import build_hop_pairs, estimate_character_volume
from scichain.masker import ScientificMasker
from scichain.pipeline import SciChainPipeline


class FlakyTokenTranslator(BaseTranslator):
    """Drops a token on the first attempt of hop 1, then succeeds on retry."""

    name = "flaky-mock"
    is_offline = True

    def __init__(self, always_fail: bool = False):
        self.calls = 0
        self.always_fail = always_fail

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        self.calls += 1
        if self.always_fail or self.calls == 1:
            return text.replace("ZXTERM001XZ", "")
        return text


class HtmlAwareMockTranslator(BaseTranslator):
    """Verifies that HTML-aware backends receive <span translate='no'> tokens."""

    name = "html-mock"
    is_offline = False
    supports_html_tags = True
    max_concurrency = 4

    def __init__(self):
        self.saw_html_span = False

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if '<span translate="no">' in text:
            self.saw_html_span = True
        return text


def test_language_chain_bounds_and_backend_validation():
    assert len(build_hop_pairs(["fr"])) == 2
    assert len(build_hop_pairs(["fr", "de", "es", "it", "pt"])) == 6

    with pytest.raises(ValueError):
        build_hop_pairs([])

    with pytest.raises(ValueError):
        build_hop_pairs(["fr", "de", "es", "it", "pt", "nl"])

    with pytest.raises(ValueError):
        build_hop_pairs(["fr", "en", "de"])

    with pytest.raises(ValueError):
        build_hop_pairs(["fr", "fr"])

    # DeepL does not support Hindi ('hi')
    deepl_t = DeepLOnlineTranslator(api_key="dummy-key")
    with pytest.raises(ValueError, match="not supported"):
        build_hop_pairs(
            ["fr", "hi"],
            backend_supported=deepl_t.supported_languages,
            backend_name=deepl_t.name,
        )


def test_route_inspector_and_volume_estimation():
    nllb = NLLBOfflineTranslator()
    pipeline = SciChainPipeline(translator=nllb, masker=ScientificMasker(use_scispacy=False))
    info = pipeline.inspect_route(["fr", "de", "ja"], texts=["Hello world" * 10])
    assert info["hop_count"] == 4
    assert info["has_pivoted_hops"] is False
    assert info["volume"]["source_chars"] == 110
    assert info["volume"]["estimated_total_chars"] == 440

    vol = estimate_character_volume(["abc", "defg"], ["fr", "es"])
    assert vol["source_chars"] == 7
    assert vol["total_hops"] == 3
    assert vol["estimated_total_chars"] == 21


def test_multi_hop_pipeline_end_to_end():
    text = "M. tuberculosis was inhibited by 100 mg/kg of Azadirachta indica and C6H12O6."
    pipeline = SciChainPipeline(
        translator=MockTranslator(),
        masker=ScientificMasker(use_scispacy=False),
    )
    res = pipeline.translate_segment(text, chain=["fr", "de", "es", "ja"])
    assert res.flagged is False
    assert len(res.hops) == 5
    assert res.final_text == text
    assert res.semantic_qa is not None
    assert res.semantic_qa.negation_mismatch is False
    assert res.semantic_qa.similarity_score == 1.0


def test_targeted_retry_recovery_and_persistent_flagging():
    text = "Compound C6H12O6 was tested."
    flaky = FlakyTokenTranslator(always_fail=False)
    p_recover = SciChainPipeline(translator=flaky, masker=ScientificMasker(use_scispacy=False))
    res_ok = p_recover.translate_segment(text, chain=["fr"])
    assert res_ok.flagged is False
    assert res_ok.final_text == text
    assert flaky.calls == 3  # hop1 fail + hop1 retry + hop2

    broken = FlakyTokenTranslator(always_fail=True)
    p_fail = SciChainPipeline(translator=broken, masker=ScientificMasker(use_scispacy=False))
    res_bad = p_fail.translate_segment(text, chain=["fr"])
    assert res_bad.flagged is True
    assert res_bad.warnings


def test_html_aware_backend_receives_span_tags():
    html_t = HtmlAwareMockTranslator()
    pipeline = SciChainPipeline(translator=html_t, masker=ScientificMasker(use_scispacy=False))
    res = pipeline.translate_segment("Glucose C6H12O6 was incubated at 37 °C.", chain=["fr", "de"])
    assert html_t.saw_html_span is True
    assert res.flagged is False
    assert res.final_text == "Glucose C6H12O6 was incubated at 37 °C."


def test_document_reassembly_preserves_paragraphs():
    long_para = " ".join([f"Sentence {i} tested C6H12O6 at 37 °C." for i in range(1, 20)])
    doc = f"{long_para}\n\nSecond paragraph with NaCl."
    pipeline = SciChainPipeline(
        translator=MockTranslator(),
        masker=ScientificMasker(use_scispacy=False),
        max_chunk_chars=180,
    )
    res = pipeline.translate_document(doc, chain=["fr"])
    # Split long_para must NOT have spurious \n\n inserted inside it
    paragraphs = res["final_text"].split("\n\n")
    assert len(paragraphs) == 2
    assert paragraphs[0] == long_para
    assert paragraphs[1] == "Second paragraph with NaCl."


def test_batch_checkpoint_chain_isolation_resume_and_concurrency(tmp_path: Path):
    rows = [
        "C6H12O6 concentration was 5.2 mM.",
        "Azadirachta indica showed p < 0.05.",
        "18F-FDG uptake was measured at 37 °C.",
        " ".join([f"Long cell sentence {i} with NaCl." for i in range(25)]),
    ]
    ckpt = tmp_path / "run.db"
    masker = ScientificMasker(use_scispacy=False)

    # Run 1: online-style concurrent batch with hop recording
    p1 = SciChainPipeline(translator=HtmlAwareMockTranslator(), masker=masker, max_chunk_chars=200)
    res1 = p1.translate_batch(
        rows,
        chain=["fr", "de"],
        checkpoint_db=ckpt,
        record_hops=True,
        max_workers=4,
    )
    assert res1["outputs"] == rows
    assert res1["qa_summary"]["resumed_from_checkpoint"] == 0
    assert "hop_1_en_to_fr" in res1["hop_columns"]
    assert "hop_3_de_to_en" in res1["hop_columns"]

    # Run 2: Hybrid fallback — switch to offline MockTranslator on SAME chain -> resumes from checkpoint
    p2 = SciChainPipeline(translator=MockTranslator(), masker=masker)
    res2 = p2.translate_batch(rows, chain=["fr", "de"], checkpoint_db=ckpt, record_hops=True)
    assert res2["outputs"] == rows
    assert res2["qa_summary"]["resumed_from_checkpoint"] == len(rows)

    # Run 3: Different chain on same DB -> must NOT hit stale cache
    res3 = p2.translate_batch(rows, chain=["es", "ja"], checkpoint_db=ckpt)
    assert res3["qa_summary"]["resumed_from_checkpoint"] == 0


def test_high_volume_2000_rows_stress_with_checkpoint(tmp_path: Path):
    rows = [f"Row {i}: Azadirachta indica with C6H12O6 at 37 °C (p < 0.05)." for i in range(2000)]
    ckpt = tmp_path / "stress_2000.db"
    pipeline = SciChainPipeline(
        translator=MockTranslator(),
        masker=ScientificMasker(use_scispacy=False),
    )
    res = pipeline.translate_batch(
        rows,
        chain=["fr", "de", "es"],
        checkpoint_db=ckpt,
        commit_every=100,
    )
    assert len(res["outputs"]) == 2000
    assert res["qa_summary"]["parity_pass_rate_pct"] == 100.0
    assert res["outputs"][0] == rows[0]
    assert res["outputs"][-1] == rows[-1]
