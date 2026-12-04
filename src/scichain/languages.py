"""Supported language definitions, chain validation rules (1 to 5 hops), and volume estimation."""

from typing import Dict, Iterable, List, Optional, Set, Tuple

SUPPORTED_LANGUAGES: Dict[str, str] = {
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "pl": "Polish",
    "ru": "Russian",
    "ar": "Arabic",
    "zh": "Chinese (Simplified)",
    "ja": "Japanese",
    "ko": "Korean",
    "tr": "Turkish",
    "sv": "Swedish",
    "hi": "Hindi",
}

MIN_HOPS = 1
MAX_HOPS = 5


def validate_language_chain(
    chain: List[str],
    backend_supported: Optional[Set[str]] = None,
    backend_name: str = "selected backend",
) -> List[str]:
    """Validate user-selected intermediate languages (1 to 5 hops, non-English)."""
    cleaned = [lang.strip().lower() for lang in chain if lang and lang.strip()]
    if len(cleaned) < MIN_HOPS or len(cleaned) > MAX_HOPS:
        raise ValueError(
            f"Language chain must contain between {MIN_HOPS} and {MAX_HOPS} "
            f"intermediate languages (got {len(cleaned)})."
        )
    for lang in cleaned:
        if lang == "en":
            raise ValueError(
                "Do not include 'en' in the intermediate chain; English is "
                "automatically used as both the source and final target."
            )
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language code '{lang}'. "
                f"Supported codes: {', '.join(sorted(SUPPORTED_LANGUAGES))}"
            )
        if backend_supported is not None and lang not in backend_supported:
            raise ValueError(
                f"Language '{lang}' ({SUPPORTED_LANGUAGES[lang]}) is not supported by {backend_name}. "
                f"Supported codes: {', '.join(sorted(backend_supported & set(SUPPORTED_LANGUAGES)))}"
            )
    for i in range(len(cleaned) - 1):
        if cleaned[i] == cleaned[i + 1]:
            raise ValueError(
                f"Consecutive duplicate language '{cleaned[i]}' is not allowed."
            )
    return cleaned


def build_hop_pairs(
    chain: List[str],
    backend_supported: Optional[Set[str]] = None,
    backend_name: str = "selected backend",
) -> List[Tuple[str, str]]:
    """Convert intermediate chain ['fr', 'de'] into [('en','fr'), ('fr','de'), ('de','en')]."""
    validated = validate_language_chain(
        chain,
        backend_supported=backend_supported,
        backend_name=backend_name,
    )
    full_route = ["en"] + validated + ["en"]
    return [(full_route[i], full_route[i + 1]) for i in range(len(full_route) - 1)]


def estimate_character_volume(texts: Iterable[str], chain: List[str]) -> Dict[str, int]:
    """Estimate total character volume across all hops: source_chars * (N + 1)."""
    validated = validate_language_chain(chain)
    total_source_chars = sum(len(t) for t in texts if t)
    total_hops = len(validated) + 1
    return {
        "source_chars": total_source_chars,
        "intermediate_hops": len(validated),
        "total_hops": total_hops,
        "estimated_total_chars": total_source_chars * total_hops,
    }
