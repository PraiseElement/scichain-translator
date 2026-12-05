"""Offline translation backend powered by Argos Translate (OpenNMT / CTranslate2)."""

import os
from pathlib import Path
import re
from typing import Callable, List, Optional, Set, Tuple
from scichain.chunker import split_sentences
from scichain.engine.base import BaseTranslator, RouteHopInfo
from scichain.validator import PlaceholderValidator


DEFAULT_LOCAL_ARGOS_DIR = Path(__file__).resolve().parents[3] / "models" / "argos"


def _fast_multilingual_split(text: str) -> List[str]:
    """Zero-network sentence splitter for Argos Translate (avoids Stanza GitHub checks)."""
    if not text or not text.strip():
        return []
    parts = re.split(r"(?<=[。！？؟])\s*", text.strip())
    sentences: List[str] = []
    for part in parts:
        if not part.strip():
            continue
        sub = split_sentences(part)
        if sub:
            sentences.extend(sub)
        else:
            sentences.append(part.strip())
    return sentences or [text.strip()]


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

    def _ensure_xdg_writable(self):
        """Fallback to workspace-local XDG dirs if ~/.config/argos-translate is not writable."""
        test_cfg = Path.home() / ".config" / "argos-translate"
        try:
            os.makedirs(test_cfg, exist_ok=True)
        except PermissionError:
            xdg_data = DEFAULT_LOCAL_ARGOS_DIR / "xdg_data"
            xdg_cfg = DEFAULT_LOCAL_ARGOS_DIR / "xdg_config"
            xdg_cache = DEFAULT_LOCAL_ARGOS_DIR / "xdg_cache"
            for d in (xdg_data, xdg_cfg, xdg_cache):
                d.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("XDG_DATA_HOME", str(xdg_data))
            os.environ.setdefault("XDG_CONFIG_HOME", str(xdg_cfg))
            os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))

    def _import_argos(self):
        self._ensure_xdg_writable()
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
        self._ensure_xdg_writable()
        try:
            import argostranslate.settings as settings  # type: ignore

            local_pkg_dir = DEFAULT_LOCAL_ARGOS_DIR / "packages"
            local_pkg_dir.mkdir(parents=True, exist_ok=True)

            settings.package_data_dir = local_pkg_dir
            pkg_dirs = list(getattr(settings, "package_dirs", []) or [])
            if local_pkg_dir not in pkg_dirs:
                pkg_dirs.insert(0, local_pkg_dir)
                settings.package_dirs = pkg_dirs

            settings.beam_size = self.beam_size
            settings.intra_threads = max(4, os.cpu_count() or 4)
            settings.compute_type = "default"
        except Exception:
            pass

        # Replace Stanza/MiniSBD sentencizer hooks with zero-network multilingual splitter
        try:
            import argostranslate.sbd as argos_sbd  # type: ignore
            import argostranslate.translate as argos_tr  # type: ignore

            if not getattr(argos_sbd, "_scichain_sbd_patched", False):
                def _fast_sbd_init(sbd_self, pkg):
                    sbd_self.pkg = pkg

                def _fast_sbd_split(sbd_self, text: str):
                    return _fast_multilingual_split(text)

                argos_sbd.StanzaSentencizer.__init__ = _fast_sbd_init
                argos_sbd.StanzaSentencizer.split_sentences = _fast_sbd_split
                argos_sbd.MiniSBDSentencizer.__init__ = _fast_sbd_init
                argos_sbd.MiniSBDSentencizer.split_sentences = _fast_sbd_split
                argos_sbd._scichain_sbd_patched = True  # type: ignore[attr-defined]
                if hasattr(argos_tr.get_installed_languages, "cache_clear"):
                    argos_tr.get_installed_languages.cache_clear()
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

    def get_installed_pairs(self, force_refresh: bool = False) -> Set[Tuple[str, str]]:
        """Return currently installed (from_code, to_code) offline Argos pairs."""
        self._configure_runtime()
        self._refresh_installed(force=force_refresh)
        return set(self._installed_pairs)

    def ensure_pair(
        self,
        source_lang: str,
        target_lang: str,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        """Ensure language pack is installed (installs pivot via English if direct pack does not exist)."""
        self._configure_runtime()
        package, _ = self._import_argos()
        self._refresh_installed(force=False)
        if (source_lang, target_lang) in self._installed_pairs:
            return

        if (
            source_lang != "en"
            and target_lang != "en"
            and (source_lang, "en") in self._installed_pairs
            and ("en", target_lang) in self._installed_pairs
        ):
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

    def download_languages(
        self,
        languages: List[str],
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> List[Tuple[str, str]]:
        """Pre-download en->lang and lang->en models persistently for offline use anytime."""
        self._configure_runtime()
        for raw_lang in languages:
            lang = raw_lang.strip().lower()
            if not lang or lang == "en":
                continue
            self.ensure_pair("en", lang, status_callback=status_callback)
            self.ensure_pair(lang, "en", status_callback=status_callback)
        return sorted(self.get_installed_pairs(force_refresh=True))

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
        if (
            (source_lang, target_lang) not in self._installed_pairs
            and source_lang != "en"
            and target_lang != "en"
        ):
            # Normalize sentinel tokens at the English pivot so minor typos don't cascade
            mid_en = translate.translate(text, source_lang, "en")
            mid_en, _ = PlaceholderValidator.normalize_placeholders(mid_en)
            if target_lang == "ar":
                mid_en = re.sub(r"(ZXTERM\d{3}XZ)['’]s\b", r"\1", mid_en)
            return translate.translate(mid_en, "en", target_lang)
        payload = (
            re.sub(r"(ZXTERM\d{3}XZ)['’]s\b", r"\1", text)
            if source_lang == "en" and target_lang == "ar"
            else text
        )
        return translate.translate(payload, source_lang, target_lang)

    def inspect_route_details(self, hop_pairs: List[Tuple[str, str]]) -> List[RouteHopInfo]:
        details: List[RouteHopInfo] = []
        try:
            self._configure_runtime()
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
