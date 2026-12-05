"""Post-hop placeholder validator and post-chain semantic/negation QA checker."""

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Set

from scichain.masker import PLACEHOLDER_PREFIX, PLACEHOLDER_SUFFIX, ScientificMasker


DIGIT_TRANSLATION_TABLE = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹०१२३४५६७८९０１２３４５６７８９",
    "0123456789012345678901234567890123456789",
)

FUZZY_TOKEN_RE = re.compile(
    r"Z+X+\s*T+E+R+M+\s*([0-9٠-٩۰-۹०-९０-９]{1,4})\s*X+Z+",
    re.IGNORECASE,
)

ARABIC_TRANSLIT_TOKEN_RE = re.compile(
    r"\(?\s*(?:زيكسترم|زكسترم)\s*([0-9٠-٩۰-۹]{1,4})\s*(?:إكس\s*زي|اكس\s*زي|XZ)?\s*\)?",
    re.IGNORECASE,
)

EXACT_TOKEN_RE = re.compile(
    rf"{PLACEHOLDER_PREFIX}\d{{3}}{PLACEHOLDER_SUFFIX}"
)

NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|none|without|cannot|can't|didn't|doesn't|don't|"
    r"wasn't|weren't|isn't|aren't|won't|wouldn't|couldn't|shouldn't|"
    r"failed\s+to|lack\s+of|lacked|absence\s+of|unable\s+to|non-significant|insignificant)\b",
    re.IGNORECASE,
)

WORD_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass
class ValidationReport:
    is_valid: bool
    repaired_text: str
    missing_tokens: List[str] = field(default_factory=list)
    extra_tokens: List[str] = field(default_factory=list)
    duplicate_tokens: List[str] = field(default_factory=list)
    repairs_made: int = 0


@dataclass
class SemanticQAReport:
    negation_mismatch: bool = False
    source_negation_count: int = 0
    final_negation_count: int = 0
    similarity_score: float = 1.0
    low_similarity_flag: bool = False
    notes: List[str] = field(default_factory=list)


class PlaceholderValidator:
    """Normalizes and validates placeholder integrity after each translation hop."""

    @staticmethod
    def normalize_placeholders(text: str) -> tuple:
        # Strip HTML <span translate="no"> wrappers before normalizing
        unwrapped = ScientificMasker.unwrap_html_tokens(text)
        repairs = 0

        def _repl(match: re.Match) -> str:
            nonlocal repairs
            raw = match.group(0)
            digits = match.group(1).translate(DIGIT_TRANSLATION_TABLE)
            canonical = f"{PLACEHOLDER_PREFIX}{int(digits):03d}{PLACEHOLDER_SUFFIX}"
            if raw != canonical:
                repairs += 1
            return canonical

        normalized = ARABIC_TRANSLIT_TOKEN_RE.sub(_repl, unwrapped)
        normalized = FUZZY_TOKEN_RE.sub(_repl, normalized)
        return normalized, repairs

    def validate(self, translated_text: str, expected_mapping: Dict[str, str]) -> ValidationReport:
        repaired_text, repairs = self.normalize_placeholders(translated_text)
        expected_set: Set[str] = set(expected_mapping.keys())

        found_list = EXACT_TOKEN_RE.findall(repaired_text)
        found_set = set(found_list)

        missing = sorted(expected_set - found_set)
        extra = sorted(found_set - expected_set)

        counts: Dict[str, int] = {}
        for tok in found_list:
            counts[tok] = counts.get(tok, 0) + 1
        duplicates = sorted(tok for tok, cnt in counts.items() if cnt > 1)

        is_valid = not missing and not extra and not duplicates
        return ValidationReport(
            is_valid=is_valid,
            repaired_text=repaired_text,
            missing_tokens=missing,
            extra_tokens=extra,
            duplicate_tokens=duplicates,
            repairs_made=repairs,
        )

    @staticmethod
    def check_semantic_qa(
        source_text: str,
        final_text: str,
        min_similarity: float = 0.35,
    ) -> SemanticQAReport:
        """Detect negation flips and severe semantic/lexical drift on multi-hop runs."""
        src_negs = NEGATION_RE.findall(source_text or "")
        fin_negs = NEGATION_RE.findall(final_text or "")
        neg_mismatch = len(src_negs) != len(fin_negs)

        src_tokens = {w.lower() for w in WORD_RE.findall(source_text or "")}
        fin_tokens = {w.lower() for w in WORD_RE.findall(final_text or "")}
        if not src_tokens and not fin_tokens:
            jaccard = 1.0
        elif not src_tokens or not fin_tokens:
            jaccard = 0.0
        else:
            jaccard = len(src_tokens & fin_tokens) / len(src_tokens | fin_tokens)

        seq_ratio = SequenceMatcher(
            None,
            (source_text or "").lower().strip(),
            (final_text or "").lower().strip(),
        ).ratio()
        similarity = round(0.5 * jaccard + 0.5 * seq_ratio, 4)
        low_sim = similarity < min_similarity

        notes: List[str] = []
        if neg_mismatch:
            notes.append(
                f"Potential negation drift: source has {len(src_negs)} negation cue(s), "
                f"back-translated text has {len(fin_negs)}."
            )
        if low_sim:
            notes.append(
                f"Low similarity score ({similarity:.2f} < {min_similarity:.2f}); review recommended."
            )

        return SemanticQAReport(
            negation_mismatch=neg_mismatch,
            source_negation_count=len(src_negs),
            final_negation_count=len(fin_negs),
            similarity_score=similarity,
            low_similarity_flag=low_sim,
            notes=notes,
        )


def export_qa_report(report_data: Dict[str, Any], output_path: Path) -> Path:
    """Write a QA audit report to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
