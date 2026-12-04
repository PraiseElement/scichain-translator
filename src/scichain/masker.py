"""3-Layer Scientific Entity Masker (DNT Glossary + YAML Regex Rules + Optional scispaCy NER)."""

import csv
from dataclasses import dataclass, field
import html
from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple


PLACEHOLDER_PREFIX = "ZXTERM"
PLACEHOLDER_SUFFIX = "XZ"

DEFAULT_REGEX_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "regex_patterns.yaml"

# CJK + Hangul + ASCII word boundary classes for post-unmasking spacing restoration
_ASCII_ALNUM = r"A-Za-z0-9"
_CJK_CHARS = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
_WORD_BOUNDARY_CHARS = f"{_ASCII_ALNUM}{_CJK_CHARS}"

NON_GENUS_WORDS = {
    "The", "This", "That", "These", "Those", "In", "On", "At", "For", "From",
    "With", "Without", "After", "Before", "During", "Under", "Over", "Between",
    "Among", "However", "Therefore", "Furthermore", "Moreover", "Although",
    "Because", "While", "When", "Where", "Table", "Figure", "Fig", "Section",
    "Chapter", "Results", "Methods", "Discussion", "Conclusion", "Introduction",
    "Abstract", "Summary", "Data", "Samples", "Control", "Group", "Patient",
    "Patients", "Study", "Studies", "Analysis", "Effect", "Effects", "Activity",
    "Extract", "Extracts", "Compound", "Compounds", "Solution", "Buffer",
    "Treatment", "Values", "Mean", "Standard", "Total", "Significant", "Using",
    "Based", "According", "Following", "Compared", "Increased", "Decreased",
    "Higher", "Lower", "High", "Low", "Normal", "Positive", "Negative", "Human",
    "Mouse", "Mice", "Rat", "Rats", "Cell", "Cells", "Protein", "Proteins",
    "Enzyme", "Enzymes", "Acid", "Acids", "Water", "Ethanol", "Methanol",
    "Chloroform", "Acetone", "Saline", "Serum", "Plasma", "Blood", "Liver",
    "Kidney", "Brain", "Heart", "Lung", "Skin", "Leaf", "Leaves", "Root", "Roots",
    "Seed", "Seeds", "Bark", "Stem", "Fruit", "Flower", "Plant", "Plants",
    "Both", "Each", "All", "Some", "Many", "Most", "Several", "Various", "Other",
    "First", "Second", "Third", "New", "Old", "Great", "Small", "Large",
}

NON_EPITHET_WORDS = {
    "and", "or", "of", "in", "on", "to", "for", "with", "by", "from", "at",
    "as", "is", "are", "was", "were", "be", "been", "being", "has", "have",
    "had", "can", "may", "will", "shall", "should", "would", "could", "did",
    "does", "do", "not", "no", "but", "if", "than", "then", "that", "which",
    "who", "whom", "whose", "extract", "extracts", "oil", "powder", "juice",
    "acid", "salt", "solution", "buffer", "group", "cells", "tissue", "model",
    "assay", "method", "test", "tests", "levels", "concentration", "dose",
    "doses", "treatment", "therapy", "patients", "rats", "mice", "samples",
    "inhibitor", "inhibitors", "receptor", "receptors", "protein", "proteins",
    "enzyme", "enzymes", "gene", "genes", "pathway", "complex", "activity",
    "effect", "effects", "response", "index", "ratio", "rate", "score", "value",
    "values", "data", "results", "analysis", "study", "studies", "showed",
    "demonstrated", "exhibited", "revealed", "indicated", "confirmed", "found",
    "caused", "induced", "reduced", "increased", "decreased", "inhibited",
    "promoted", "prevented", "contained", "contains", "produced", "yielded",
}

LATIN_EPITHET_SUFFIXES = (
    "a", "ae", "is", "us", "um", "ii", "i", "ensis", "ense", "oides",
    "ica", "icum", "icus", "ina", "inum", "inus", "ata", "atum", "atus",
    "osa", "osum", "osus", "alis", "ale", "aris", "are", "ella", "ola",
    "fer", "fera", "ferum", "flora", "florum", "folia", "folium", "phylla",
    "phyllum", "carpa", "carpum", "sperma", "spermum", "stachys", "myces",
    "coccus", "bacillus", "bacter", "virus", "coli", "aureus", "niger",
    "albus", "alba", "rubra", "rubrum", "viridis", "vulgaris", "sativa",
    "sativum", "officinalis", "officinale", "indica", "indicum", "tuberculosis",
    "falciparum", "aeruginosa", "pneumoniae", "typhi", "elegans", "melanogaster",
)

DEFAULT_KNOWN_NODIGIT_FORMULAS: Set[str] = {
    "NaCl", "KCl", "HCl", "NaOH", "KOH", "CuO", "ZnO", "MgO", "CaO", "FeO", "CO", "NO",
}

CATEGORY_COLORS: Dict[str, str] = {
    "DNT_GLOSSARY": "#ede9fe",
    "CITATION": "#e0f2fe",
    "RADIOTRACER": "#fce7f3",
    "CHEMICAL_IUPAC": "#fef3c7",
    "CHEMICAL_FORMULA": "#dcfce7",
    "MEASUREMENT": "#f3e8ff",
    "BINOMIAL_SPECIES": "#d1fae5",
}


@dataclass
class MaskedEntity:
    placeholder: str
    original: str
    category: str
    start: int
    end: int


@dataclass
class MaskResult:
    masked_text: str
    mapping: Dict[str, str]
    entities: List[MaskedEntity] = field(default_factory=list)


class ScientificMasker:
    """Detects and locks scientific terms using DNT glossary, YAML regex rules, and optional scispaCy."""

    def __init__(
        self,
        custom_dnt_terms: Optional[List[str]] = None,
        dnt_file: Optional[Path] = None,
        regex_config_file: Optional[Path] = None,
        use_scispacy: bool = True,
        scispacy_model: str = "en_ner_bc5cdr_md",
    ):
        self.dnt_terms: List[str] = []
        if dnt_file and Path(dnt_file).exists():
            self.dnt_terms.extend(self._load_dnt_file(Path(dnt_file)))
        if custom_dnt_terms:
            self.dnt_terms.extend([t.strip() for t in custom_dnt_terms if t and t.strip()])
        self.dnt_terms = sorted(set(self.dnt_terms), key=len, reverse=True)

        self.nlp = None
        self.scispacy_active = False
        if use_scispacy:
            self._try_load_scispacy(scispacy_model)

        self.known_nodigit_formulas: Set[str] = set(DEFAULT_KNOWN_NODIGIT_FORMULAS)
        cfg_path = Path(regex_config_file) if regex_config_file else DEFAULT_REGEX_CONFIG_PATH
        self._compile_patterns(cfg_path if cfg_path.exists() else None)

    @staticmethod
    def _load_dnt_file(path: Path) -> List[str]:
        """Load Do-Not-Translate terms from a .txt (one per line) or .csv file."""
        ext = path.suffix.lower()
        terms: List[str] = []
        if ext == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.reader(fh)
                rows = list(reader)
            if not rows:
                return []
            header = [c.strip().lower() for c in rows[0]]
            term_col = 0
            start_idx = 0
            for candidate in ("term", "dnt", "dnt_term", "word", "entity"):
                if candidate in header:
                    term_col = header.index(candidate)
                    start_idx = 1
                    break
            for row in rows[start_idx:]:
                if term_col < len(row):
                    val = row[term_col].strip()
                    if val and not val.startswith("#"):
                        terms.append(val)
            return terms

        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                terms.append(stripped)
        return terms

    def _try_load_scispacy(self, model_name: str):
        try:
            import spacy  # type: ignore
            self.nlp = spacy.load(model_name)
            self.scispacy_active = True
        except Exception:
            self.nlp = None
            self.scispacy_active = False

    @staticmethod
    def _parse_regex_flags(flag_names: List[str]) -> int:
        flags = 0
        for name in flag_names:
            flags |= getattr(re, str(name).upper(), 0)
        return flags

    def _compile_patterns(self, config_path: Optional[Path] = None):
        loaded_patterns: Dict[str, Tuple[str, int]] = {}
        if config_path and config_path.exists():
            try:
                import yaml  # type: ignore

                raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
                for key, spec in (raw.get("patterns") or {}).items():
                    if isinstance(spec, dict) and spec.get("regex"):
                        loaded_patterns[key] = (
                            spec["regex"],
                            self._parse_regex_flags(spec.get("flags", [])),
                        )
                if raw.get("known_nodigit_formulas"):
                    self.known_nodigit_formulas = set(raw["known_nodigit_formulas"])
            except Exception:
                loaded_patterns = {}

        def _get(name: str, default_regex: str, default_flags: int = 0) -> re.Pattern:
            if name in loaded_patterns:
                pat, flg = loaded_patterns[name]
                return re.compile(pat, flg)
            return re.compile(default_regex, default_flags)

        self.re_citation = _get(
            "citation",
            r"\([A-Z][A-Za-z\-]+(?:\s+(?:&|and)\s+[A-Z][A-Za-z\-]+|\s+et\s+al\.?)?,\s*\d{4}[a-z]?(?:;\s*[A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,\s*\d{4}[a-z]?)*\)"
            r"|\[\d+(?:\s*[-–,]\s*\d+)*\]",
        )
        self.re_radiotracer = _get(
            "radiotracer",
            r"(?:\[\d{1,3}m?[A-Z][a-z]?\][\-\s]?[A-Za-z0-9\-]+|\b\d{1,3}m?[A-Z][a-z]?-[A-Z][A-Za-z0-9\-]{1,})",
        )
        self.re_iupac = _get(
            "iupac",
            r"(?:\(\d+[RS](?:,\d+[RS])*\)-|\b(?:[N,O,S](?:,[N,O,S])*|\d+(?:,\d+)*)-)"
            r"[A-Za-z0-9,\-\(\)\[\]]{3,}(?:\s+(?:acid|ester|ether|salt|chloride|sulfate|sulphate|oxide|hydroxide|acetate|citrate|phosphate|nitrate|amine|amide))?",
            re.IGNORECASE,
        )
        self.re_formula = _get(
            "formula",
            r"\b(?:(?:[A-Z][a-z]?\d*|\([A-Z][a-zA-Z0-9]+\)\d*){2,}(?:[+-]|\d+[+-])?)\b",
        )
        self.re_measurement = _get(
            "measurement",
            r"(?:\b[pP]\s*[<>=≤≥]\s*0?\.\d+\b)"
            r"|(?:\b\d+(?:\.\d+)?(?:\s*[±]\s*\d+(?:\.\d+)?)?\s*"
            r"(?:mg/kg|µg/mL|ug/mL|mg/mL|ng/mL|g/L|mg/L|mmol/L|µmol/L|mol/L|mM|µM|uM|nM|pM|kDa|Da|"
            r"mL|µL|uL|kg|mg|µg|ug|ng|pg|nm|µm|mm|cm|ns|ps|ms|kV|mV|MHz|kHz|Hz|MBq|GBq|mCi|µCi|"
            r"°C|°F|K|rpm|%|kcal/mol|kJ/mol|Å)(?!\w))",
        )
        self.re_abbrev_binomial = _get(
            "abbrev_binomial",
            r"\b([A-Z])\.\s+([a-z]{3,24})\b",
        )
        self.re_full_binomial = _get(
            "full_binomial",
            r"\b([A-Z][a-z]{2,24})\s+([a-z]{3,24})(?:\s+(?:var\.|subsp\.|ssp\.|f\.)\s+[a-z]{3,20})?\b",
        )

    def _is_valid_formula(self, token: str) -> bool:
        if token in self.known_nodigit_formulas:
            return True
        if not any(ch.isdigit() for ch in token):
            return False
        if len(token) <= 2:
            return False
        return bool(re.match(r"^(?:[A-Z][a-z]?\d*|\([A-Za-z0-9]+\)\d+)+(?:\d*[+-])?$", token))

    @staticmethod
    def _is_likely_binomial(genus: str, epithet: str) -> bool:
        if genus in NON_GENUS_WORDS:
            return False
        if epithet in NON_EPITHET_WORDS:
            return False
        return epithet.endswith(LATIN_EPITHET_SUFFIXES)

    def _collect_candidates(self, text: str) -> List[Tuple[int, int, str]]:
        candidates: List[Tuple[int, int, str]] = []

        # Layer 1: Custom DNT glossary
        for term in self.dnt_terms:
            pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
            for m in pattern.finditer(text):
                candidates.append((m.start(), m.end(), "DNT_GLOSSARY"))

        # Layer 2: Regex rules
        for m in self.re_citation.finditer(text):
            candidates.append((m.start(), m.end(), "CITATION"))

        for m in self.re_radiotracer.finditer(text):
            candidates.append((m.start(), m.end(), "RADIOTRACER"))

        for m in self.re_iupac.finditer(text):
            candidates.append((m.start(), m.end(), "CHEMICAL_IUPAC"))

        for m in self.re_measurement.finditer(text):
            candidates.append((m.start(), m.end(), "MEASUREMENT"))

        for m in self.re_formula.finditer(text):
            if self._is_valid_formula(m.group(0)):
                candidates.append((m.start(), m.end(), "CHEMICAL_FORMULA"))

        for m in self.re_abbrev_binomial.finditer(text):
            epithet = m.group(2)
            if epithet not in NON_EPITHET_WORDS and epithet.endswith(LATIN_EPITHET_SUFFIXES):
                candidates.append((m.start(), m.end(), "BINOMIAL_SPECIES"))

        for m in self.re_full_binomial.finditer(text):
            genus, epithet = m.group(1), m.group(2)
            if self._is_likely_binomial(genus, epithet):
                candidates.append((m.start(), m.end(), "BINOMIAL_SPECIES"))

        # Layer 3: Optional scispaCy NER
        if self.nlp is not None:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in {"CHEMICAL", "ENTITY", "TAXON", "ORGANISM"}:
                    candidates.append((ent.start_char, ent.end_char, f"SCISPACY_{ent.label_}"))

        return candidates

    @staticmethod
    def _resolve_overlaps(candidates: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
        sorted_cands = sorted(candidates, key=lambda x: (-(x[1] - x[0]), x[0]))
        selected: List[Tuple[int, int, str]] = []
        for start, end, cat in sorted_cands:
            if any(not (end <= s or start >= e) for s, e, _ in selected):
                continue
            selected.append((start, end, cat))
        return sorted(selected, key=lambda x: x[0])

    @staticmethod
    def wrap_html_tokens(text: str) -> str:
        """Wrap sentinel tokens in <span translate="no">...</span> for HTML-aware APIs."""
        return re.sub(
            rf"(?<!>)\b({PLACEHOLDER_PREFIX}\d{{3}}{PLACEHOLDER_SUFFIX})\b(?!<)",
            r'<span translate="no">\1</span>',
            text,
        )

    @staticmethod
    def unwrap_html_tokens(text: str) -> str:
        """Strip <span translate="no">...</span> wrappers around sentinel tokens."""
        return re.sub(
            rf'<span\s+translate=["\']no["\']\s*>\s*({PLACEHOLDER_PREFIX}\s*\d{{1,4}}\s*{PLACEHOLDER_SUFFIX})\s*</span>',
            r"\1",
            text,
            flags=re.IGNORECASE,
        )

    def mask(self, text: str, use_html_tags: bool = False) -> MaskResult:
        candidates = self._collect_candidates(text)
        spans = self._resolve_overlaps(candidates)

        if not spans:
            return MaskResult(masked_text=text, mapping={}, entities=[])

        out_parts: List[str] = []
        mapping: Dict[str, str] = {}
        entities: List[MaskedEntity] = []
        last_idx = 0

        for idx, (start, end, category) in enumerate(spans, start=1):
            placeholder = f"{PLACEHOLDER_PREFIX}{idx:03d}{PLACEHOLDER_SUFFIX}"
            original = text[start:end]
            out_parts.append(text[last_idx:start])
            out_parts.append(
                f'<span translate="no">{placeholder}</span>' if use_html_tags else placeholder
            )
            mapping[placeholder] = original
            entities.append(
                MaskedEntity(
                    placeholder=placeholder,
                    original=original,
                    category=category,
                    start=start,
                    end=end,
                )
            )
            last_idx = end

        out_parts.append(text[last_idx:])
        return MaskResult(
            masked_text="".join(out_parts),
            mapping=mapping,
            entities=entities,
        )

    @staticmethod
    def unmask(text: str, mapping: Dict[str, str]) -> str:
        if not mapping:
            return text
        result = ScientificMasker.unwrap_html_tokens(text)
        for placeholder, original in mapping.items():
            # Restore clean word-boundary spacing lost during CJK or agglutinative hops
            result = re.sub(
                rf"(?<=[{_WORD_BOUNDARY_CHARS}]){re.escape(placeholder)}",
                f" {placeholder}",
                result,
            )
            result = re.sub(
                rf"{re.escape(placeholder)}(?=[{_WORD_BOUNDARY_CHARS}])",
                f"{placeholder} ",
                result,
            )
            result = result.replace(placeholder, original)
        result = re.sub(r"[ ]{2,}", " ", result)
        return result

    @staticmethod
    def render_highlighted_html(text: str, entities: List[MaskedEntity]) -> str:
        """Render source text with inline colored badges for dry-run Mask Preview."""
        if not entities:
            return f"<div style='line-height:1.7'>{html.escape(text)}</div>"
        parts: List[str] = []
        last_idx = 0
        for ent in sorted(entities, key=lambda e: e.start):
            parts.append(html.escape(text[last_idx:ent.start]))
            bg = CATEGORY_COLORS.get(ent.category, "#e2e8f0")
            parts.append(
                f"<span style='background:{bg};color:#0f172a;padding:2px 6px;"
                f"border-radius:4px;font-weight:600;margin:0 1px;' "
                f"title='{html.escape(ent.category)} → {html.escape(ent.placeholder)}'>"
                f"{html.escape(ent.original)}"
                f"<sub style='font-size:0.7em;opacity:0.75;margin-left:3px;'>"
                f"{html.escape(ent.category)}</sub></span>"
            )
            last_idx = ent.end
        parts.append(html.escape(text[last_idx:]))
        return f"<div style='line-height:1.9;font-size:1.02rem;'>{''.join(parts)}</div>"
