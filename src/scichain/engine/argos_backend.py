"""Offline translation backend powered by Argos Translate (OpenNMT / CTranslate2)."""

import os
from typing import Callable, List, Optional, Set, Tuple
from scichain.engine.base import BaseTranslator, RouteHopInfo


class ArgosTranslator(BaseTranslator):
    """100% local offline translator using argostranslate packages."""

    name = "argos-offline"
    is_offline = True
    supports_html_tags = False
    max_concurrency = 1
    supported_languages = {
        "en", "fr", "de", "es", "it", "pt", "nl", "pl",
        "ru", "ar", "zh", "ja", "ko", "tr", "sv", "hi",
    }

    def __init__(self, auto_install: bool = True, beam_size: int = 2):
        self.auto_install = auto_install
        self.beam_size = beam_size
        self._index_updated = False
        self._installed_pairs: Set[Tuple[str, str]] = set()
        self._installed_loaded = False
        self._configured_runtime = False

    def _import_argos(self):
        try:
            import argostranslate.package as package  # type: ignore
            import argostranslate.translate as translate  # type: ignore
            return package, translate
        except ImportError as exc:
            raise RuntimeError(
                "argostranslate is not installed. Run: pip install argostranslate"
            ) from exc

    def _configure_runtime(self):
        if self._configured_runtime:
            return
        try:
            import argostranslate.settings as settings  # type: ignore

            settings.beam_size = self.beam_size
            settings.intra_threads = max(4, os.cpu_count() or 4)
        except Exception:
            pass
        self._configured_runtime = True

    def _refresh_installed(self, force: bool = False):
        if self._installed_loaded and not force:
            return
        package, _ = self._import_argos()
        self._installed_pairs = {
            (pkg.from_code, pkg.to_code) for pkg in package.get_installed_packages()
        }
        self._installed_loaded = True

    def ensure_pair(
        self,
        source_lang: str,
        target_lang: str,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        """Ensure language pack is installed (installs pivot via English if direct pack does not exist)."""
        package, _ = self._import_argos()
        self._refresh_installed(force=False)
        if (source_lang, target_lang) in self._installed_pairs:
            return

        if not self.auto_install:
            raise RuntimeError(
                f"Argos package {source_lang}->{target_lang} is not installed and auto_install=False."
            )

        if not self._index_updated:
            if status_callback:
                status_callback("Updating offline Argos package index...")
            package.update_package_index()
            self._index_updated = True

        available = package.get_available_packages()
        direct = next(
            (p for p in available if p.from_code == source_lang and p.to_code == target_lang),
            None,
        )
        if direct is not None:
            if status_callback:
                status_callback(
                    f"Downloading offline Argos model {source_lang.upper()} → {target_lang.upper()} "
                    "(~120 MB, one-time setup)..."
                )
            package.install_from_path(direct.download())
            self._refresh_installed(force=True)
            return

        # Fallback: install source->en and en->target so Argos can pivot locally
        if source_lang != "en" and target_lang != "en":
            self.ensure_pair(source_lang, "en", status_callback=status_callback)
            self.ensure_pair("en", target_lang, status_callback=status_callback)
            return

        raise RuntimeError(
            f"No Argos Translate package available for {source_lang} -> {target_lang}."
        )

    def prepare_chain(
        self,
        hop_pairs: List[Tuple[str, str]],
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._configure_runtime()
        _, translate = self._import_argos()
        for src, tgt in hop_pairs:
            self.ensure_pair(src, tgt, status_callback=status_callback)
            if status_callback:
                status_callback(
                    f"Loading offline model {src.upper()} → {tgt.upper()} into memory..."
                )
            try:
                translate.get_translation_from_codes(src, tgt)
            except Exception:
                pass

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return text
        self._configure_runtime()
        _, translate = self._import_argos()
        self.ensure_pair(source_lang, target_lang)
        return translate.translate(text, source_lang, target_lang)

    def inspect_route_details(self, hop_pairs: List[Tuple[str, str]]) -> List[RouteHopInfo]:
        details: List[RouteHopInfo] = []
        try:
            self._refresh_installed(force=True)
        except Exception:
            return super().inspect_route_details(hop_pairs)

        for src, tgt in hop_pairs:
            if (src, tgt) in self._installed_pairs:
                details.append(
                    RouteHopInfo(
                        source_lang=src,
                        target_lang=tgt,
                        mode="direct",
                        note=f"{src.upper()} -> {tgt.upper()} (Direct local Argos model)",
                    )
                )
            elif src != "en" and tgt != "en":
                details.append(
                    RouteHopInfo(
                        source_lang=src,
                        target_lang=tgt,
                        mode="pivoted",
                        note=(
                            f"{src.upper()} -> {tgt.upper()} "
                            f"(Pivoted via EN if no direct Argos pack exists — consider NLLB-200 for direct offline hops)"
                        ),
                    )
                )
            else:
                details.append(
                    RouteHopInfo(
                        source_lang=src,
                        target_lang=tgt,
                        mode="auto_download",
                        note=f"{src.upper()} -> {tgt.upper()} (Will auto-download direct Argos pack)",
                    )
                )
        return details
