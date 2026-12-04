"""Abstract base interface for all SciChain translation backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple


@dataclass
class RouteHopInfo:
    source_lang: str
    target_lang: str
    mode: str  # "direct" | "pivoted" | "auto_download"
    note: str


class BaseTranslator(ABC):
    name: str = "base"
    is_offline: bool = False
    supports_html_tags: bool = False
    uses_native_batch: bool = False
    max_concurrency: int = 1
    supported_languages: Optional[Set[str]] = None

    def prepare_chain(
        self,
        hop_pairs: List[Tuple[str, str]],
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Optional pre-flight hook (e.g., downloading/warming offline models with live status)."""
        return None

    @abstractmethod
    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate a single string from source_lang to target_lang."""
        raise NotImplementedError

    def translate_batch(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        """Translate a batch of strings (subclasses may override with native batched inference)."""
        return [self.translate(t, source_lang, target_lang) for t in texts]

    def inspect_route_details(self, hop_pairs: List[Tuple[str, str]]) -> List[RouteHopInfo]:
        """Structured diagnostics for each hop (direct vs. pivoted)."""
        return [
            RouteHopInfo(
                source_lang=src,
                target_lang=tgt,
                mode="direct",
                note=f"{src.upper()} -> {tgt.upper()} ({self.name}, direct)",
            )
            for src, tgt in hop_pairs
        ]

    def inspect_route(self, hop_pairs: List[Tuple[str, str]]) -> List[str]:
        """Human-readable diagnostics for each hop."""
        return [info.note for info in self.inspect_route_details(hop_pairs)]
