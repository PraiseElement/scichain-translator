"""Sentence-safe text chunker using spaCy (with regex fallback) that preserves scientific terms."""

from dataclasses import dataclass
import re
from typing import List, Optional


DEFAULT_MAX_CHUNK_CHARS = 3500

PROTECTED_ABBREVS = [
    r"et al\.",
    r"e\.g\.",
    r"i\.e\.",
    r"Fig\.",
    r"Figs\.",
    r"Eq\.",
    r"Ref\.",
    r"Dr\.",
    r"Prof\.",
    r"Mr\.",
    r"Mrs\.",
    r"Ms\.",
    r"vs\.",
    r"approx\.",
    r"var\.",
    r"subsp\.",
    r"ssp\.",
    r"sp\.",
    r"spp\.",
]

DOT_SENTINEL = "<DOT>"
_SPACY_SENTENCIZER = None
_SPACY_CHECKED = False


@dataclass
class TextChunk:
    text: str
    paragraph_index: int
    is_continuation: bool = False


def _get_spacy_sentencizer():
    global _SPACY_SENTENCIZER, _SPACY_CHECKED
    if _SPACY_CHECKED:
        return _SPACY_SENTENCIZER
    _SPACY_CHECKED = True
    try:
        import spacy  # type: ignore

        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        _SPACY_SENTENCIZER = nlp
    except Exception:
        _SPACY_SENTENCIZER = None
    return _SPACY_SENTENCIZER


def _protect_dots(text: str) -> str:
    protected = text
    for abbrev in PROTECTED_ABBREVS:
        protected = re.sub(
            rf"\b({abbrev})",
            lambda m: m.group(1).replace(".", DOT_SENTINEL),
            protected,
            flags=re.IGNORECASE,
        )
    # Protect genus initials (M. tuberculosis) and decimal numbers (0.05)
    protected = re.sub(r"\b([A-Z])\.(\s+[a-z]{3,})", rf"\1{DOT_SENTINEL}\2", protected)
    protected = re.sub(r"(\d)\.(\d)", rf"\1{DOT_SENTINEL}\2", protected)
    return protected


def split_sentences(text: str, use_spacy: bool = True) -> List[str]:
    """Split text into sentences without breaking scientific abbreviations or genus initials."""
    if not text or not text.strip():
        return []

    protected = _protect_dots(text.strip())
    nlp = _get_spacy_sentencizer() if use_spacy else None

    if nlp is not None:
        doc = nlp(protected)
        raw_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    else:
        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])", protected)

    return [s.replace(DOT_SENTINEL, ".").strip() for s in raw_sentences if s.strip()]


def chunk_document(text: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> List[TextChunk]:
    """Segment text into sentence-safe chunks while tracking paragraph boundaries."""
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    chunks: List[TextChunk] = []

    for para_idx, para in enumerate(paragraphs):
        if len(para) <= max_chars:
            chunks.append(TextChunk(text=para, paragraph_index=para_idx, is_continuation=False))
            continue

        sentences = split_sentences(para)
        sent_buf: List[str] = []
        sent_len = 0
        first_part = True
        for sent in sentences:
            if sent_buf and sent_len + len(sent) + 1 > max_chars:
                chunks.append(
                    TextChunk(
                        text=" ".join(sent_buf),
                        paragraph_index=para_idx,
                        is_continuation=not first_part,
                    )
                )
                first_part = False
                sent_buf = [sent]
                sent_len = len(sent)
            else:
                sent_buf.append(sent)
                sent_len += len(sent) + (1 if len(sent_buf) > 1 else 0)
        if sent_buf:
            chunks.append(
                TextChunk(
                    text=" ".join(sent_buf),
                    paragraph_index=para_idx,
                    is_continuation=not first_part,
                )
            )

    return chunks


def reassemble_chunks(chunks: List[TextChunk], translated_texts: List[str]) -> str:
    """Reassemble translated chunks, joining split paragraphs with spaces and paragraphs with blank lines."""
    if not chunks:
        return ""
    paragraphs: List[str] = []
    for chunk, trans in zip(chunks, translated_texts):
        if chunk.is_continuation and paragraphs:
            paragraphs[-1] = f"{paragraphs[-1]} {trans}"
        else:
            paragraphs.append(trans)
    return "\n\n".join(paragraphs)


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> List[str]:
    """Group paragraphs/sentences into chunks <= max_chars without cutting mid-sentence."""
    return [c.text for c in chunk_document(text, max_chars=max_chars)]
