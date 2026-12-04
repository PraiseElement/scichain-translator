"""Online translation backends (Google Translate & DeepL API) with HTML protection and thread-safe retries."""

import threading
import time
from typing import Optional
from scichain.engine.base import BaseTranslator


class GoogleOnlineTranslator(BaseTranslator):
    """Online Google Translate adapter (official Google Cloud API or throttled web adapter)."""

    name = "google-online"
    is_offline = False
    max_concurrency = 4
    supported_languages = {
        "en", "fr", "de", "es", "it", "pt", "nl", "pl",
        "ru", "ar", "zh", "ja", "ko", "tr", "sv", "hi",
    }

    def __init__(
        self,
        delay_seconds: float = 0.35,
        max_retries: int = 3,
        use_official_api: bool = False,
        project_id: Optional[str] = None,
    ):
        self.delay_seconds = delay_seconds
        self.max_retries = max_retries
        self.use_official_api = use_official_api
        self.project_id = project_id
        self.supports_html_tags = bool(use_official_api)
        self._last_call = 0.0
        self._lock = threading.Lock()
        self._cloud_client = None

    def _throttle(self):
        with self._lock:
            now = time.time()
            elapsed = now - self._last_call
            if elapsed < self.delay_seconds:
                time.sleep(self.delay_seconds - elapsed)
            self._last_call = time.time()

    def _translate_official_cloud(self, text: str, src: str, tgt: str) -> str:
        try:
            from google.cloud import translate_v2 as translate_v2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "google-cloud-translate is not installed. Run: pip install google-cloud-translate"
            ) from exc

        if self._cloud_client is None:
            self._cloud_client = translate_v2.Client()
        res = self._cloud_client.translate(
            text,
            source_language=src,
            target_language=tgt,
            format_="html" if self.supports_html_tags else "text",
        )
        return res["translatedText"]

    def _translate_web(self, text: str, src: str, tgt: str) -> str:
        try:
            from deep_translator import GoogleTranslator  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "deep-translator is not installed. Run: pip install deep-translator"
            ) from exc

        result = GoogleTranslator(source=src, target=tgt).translate(text)
        if result is None:
            raise RuntimeError("Empty response from GoogleTranslator")
        return result

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        # deep-translator expects 'zh-CN' for Simplified Chinese
        src = "zh-CN" if source_lang == "zh" else source_lang
        tgt = "zh-CN" if target_lang == "zh" else target_lang

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                if self.use_official_api:
                    return self._translate_official_cloud(text, src, tgt)
                return self._translate_web(text, src, tgt)
            except Exception as err:
                last_err = err
                time.sleep(1.5 * (2 ** attempt))

        raise RuntimeError(
            f"Google translation failed after {self.max_retries} attempts: {last_err}"
        )


class DeepLOnlineTranslator(BaseTranslator):
    """Official DeepL API backend with native HTML tag protection (ignore_tags / translate='no')."""

    name = "deepl-online"
    is_offline = False
    supports_html_tags = True
    max_concurrency = 4
    # DeepL supports ~30+ languages (excludes Hindi 'hi')
    supported_languages = {
        "en", "fr", "de", "es", "it", "pt", "nl", "pl",
        "ru", "ar", "zh", "ja", "ko", "tr", "sv",
    }

    TARGET_MAP = {
        "en": "EN-US",
        "pt": "PT-PT",
        "zh": "ZH-HANS",
    }

    def __init__(self, api_key: str, max_retries: int = 3, use_html_protection: bool = True):
        if not api_key or not api_key.strip():
            raise ValueError("A DeepL API key is required for DeepLOnlineTranslator.")
        self.api_key = api_key.strip()
        self.max_retries = max_retries
        self.supports_html_tags = use_html_protection
        self._client = None
        self._lock = threading.Lock()

    def _get_client(self):
        with self._lock:
            if self._client is None:
                try:
                    import deepl  # type: ignore
                except ImportError as exc:
                    raise RuntimeError("deepl is not installed. Run: pip install deepl") from exc
                self._client = deepl.Translator(self.api_key)
            return self._client

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        client = self._get_client()
        src = source_lang.upper()
        tgt = self.TARGET_MAP.get(target_lang.lower(), target_lang.upper())

        kwargs = {"source_lang": src, "target_lang": tgt}
        if self.supports_html_tags:
            kwargs["tag_handling"] = "html"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                res = client.translate_text(text, **kwargs)
                return str(res)
            except Exception as err:
                last_err = err
                time.sleep(1.5 * (2 ** attempt))

        raise RuntimeError(
            f"DeepL translation failed after {self.max_retries} attempts: {last_err}"
        )
