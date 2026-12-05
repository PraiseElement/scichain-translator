"""Online translation backends (Google Translate & DeepL API) with HTML protection and thread-safe retries."""

import re
import threading
import time
from typing import List, Optional, Tuple
import requests
from scichain.chunker import split_sentences
from scichain.engine.base import BaseTranslator


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    """Split an oversized sentence on whitespace without breaking ZXTERM placeholders."""
    tokens = re.findall(r"\S+", sentence)
    if not tokens:
        return [sentence]
    pieces: List[str] = []
    buf: List[str] = []
    buf_len = 0
    for tok in tokens:
        add_len = len(tok) + (1 if buf else 0)
        if buf and buf_len + add_len > max_chars:
            pieces.append(" ".join(buf))
            buf = [tok]
            buf_len = len(tok)
        elif not buf and len(tok) > max_chars:
            for start in range(0, len(tok), max_chars):
                pieces.append(tok[start : start + max_chars])
        else:
            buf.append(tok)
            buf_len += add_len
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def _split_text_for_web(text: str, max_chars: int) -> List[Tuple[str, str]]:
    """Split text into <= max_chars pieces while preserving exact newline/space separators."""
    lines = text.split("\n")
    raw_items: List[Tuple[str, str]] = []

    buf_lines: List[str] = []
    buf_len = 0

    def _flush_lines():
        nonlocal buf_lines, buf_len
        if buf_lines:
            raw_items.append(("\n".join(buf_lines), ""))
            buf_lines = []
            buf_len = 0

    for idx, line in enumerate(lines):
        has_newline_after = idx < len(lines) - 1
        if len(line) <= max_chars:
            add_len = len(line) + (1 if buf_lines else 0)
            if buf_lines and buf_len + add_len > max_chars:
                # Terminate previous buffered block with newline
                prev_text, _ = ("\n".join(buf_lines), "")
                raw_items.append((prev_text, "\n"))
                buf_lines = [line]
                buf_len = len(line)
            else:
                buf_lines.append(line)
                buf_len += add_len
            if not has_newline_after:
                _flush_lines()
        else:
            if buf_lines:
                raw_items.append(("\n".join(buf_lines), "\n"))
                buf_lines = []
                buf_len = 0

            sentences = split_sentences(line)
            sent_pieces: List[str] = []
            for sent in sentences:
                if len(sent) <= max_chars:
                    sent_pieces.append(sent)
                else:
                    sent_pieces.extend(_split_long_sentence(sent, max_chars))

            cur_sents: List[str] = []
            cur_len = 0
            for sp in sent_pieces:
                add_s = len(sp) + (1 if cur_sents else 0)
                if cur_sents and cur_len + add_s > max_chars:
                    raw_items.append((" ".join(cur_sents), " "))
                    cur_sents = [sp]
                    cur_len = len(sp)
                else:
                    cur_sents.append(sp)
                    cur_len += add_s
            if cur_sents:
                raw_items.append((" ".join(cur_sents), "\n" if has_newline_after else ""))

    if buf_lines:
        _flush_lines()

    return raw_items


class _DeepLRestFallback:
    """Lightweight DeepL REST client used only if the deepl package is unavailable."""

    def __init__(self, auth_key: str):
        self.auth_key = auth_key
        self.base_url = (
            "https://api-free.deepl.com/v2/translate"
            if auth_key.endswith(":fx")
            else "https://api.deepl.com/v2/translate"
        )

    def translate_text(
        self,
        text,
        source_lang: Optional[str] = None,
        target_lang: str = "EN-US",
        tag_handling: Optional[str] = None,
    ):
        is_batch = isinstance(text, list)
        texts = text if is_batch else [text]
        payload = {
            "text": texts,
            "target_lang": target_lang,
        }
        if source_lang:
            payload["source_lang"] = source_lang
        if tag_handling:
            payload["tag_handling"] = tag_handling

        resp = requests.post(
            self.base_url,
            headers={
                "Authorization": f"DeepL-Auth-Key {self.auth_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=30,
        )
        if resp.status_code in (401, 403):
            raise RuntimeError(f"DeepL Authorization failed ({resp.status_code}): {resp.text}")
        if resp.status_code == 456:
            raise RuntimeError("DeepL QuotaExceeded: monthly character limit reached.")
        resp.raise_for_status()
        translations = [item["text"] for item in resp.json()["translations"]]
        return translations if is_batch else translations[0]


class GoogleOnlineTranslator(BaseTranslator):
    """Online Google Translate adapter (official Google Cloud API or throttled auto-chunked web adapter)."""

    name = "google-online"
    is_offline = False
    supported_languages = {
        "en", "fr", "de", "es", "it", "pt", "nl", "pl",
        "ru", "ar", "zh", "ja", "ko", "tr", "sv", "hi",
    }

    def __init__(
        self,
        delay_seconds: float = 0.6,
        max_retries: int = 3,
        use_official_api: bool = False,
        project_id: Optional[str] = None,
        max_web_chars: int = 1200,
    ):
        self.delay_seconds = delay_seconds
        self.max_retries = max_retries
        self.use_official_api = use_official_api
        self.project_id = project_id
        self.max_web_chars = max(300, max_web_chars)
        self.supports_html_tags = bool(use_official_api)
        self.max_concurrency = 4 if use_official_api else 1
        self._last_call = 0.0
        self._lock = threading.Lock()
        self._cloud_client = None
        self._session = requests.Session()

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
            raise ImportError(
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
            resp = self._session.post(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": src, "tl": tgt, "dt": "t"},
                data={"q": text},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                translated = "".join(seg[0] for seg in data[0] if seg and seg[0])
                if translated:
                    return translated
        except Exception:
            pass

        try:
            from deep_translator import GoogleTranslator  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Google web translation failed and deep-translator is not installed."
            ) from exc

        result = GoogleTranslator(source=src, target=tgt).translate(text)
        if result is None:
            raise RuntimeError("Empty response from GoogleTranslator")
        return result

    def _translate_single_piece(self, piece: str, src: str, tgt: str) -> str:
        if not piece or not piece.strip():
            return piece

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                if self.use_official_api:
                    return self._translate_official_cloud(piece, src, tgt)
                return self._translate_web(piece, src, tgt)
            except ImportError as err:
                raise RuntimeError(str(err)) from err
            except Exception as err:
                last_err = err
                if attempt < self.max_retries - 1:
                    time.sleep(2.0 * (2 ** attempt))

        raise RuntimeError(
            f"Google translation failed after {self.max_retries} attempts: {last_err}"
        )

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return text

        # Google web & gtx expect 'zh-CN' for Simplified Chinese
        src = "zh-CN" if source_lang == "zh" else source_lang
        tgt = "zh-CN" if target_lang == "zh" else target_lang

        if self.use_official_api or len(text) <= self.max_web_chars:
            return self._translate_single_piece(text, src, tgt)

        pieces = _split_text_for_web(text, self.max_web_chars)
        out_parts: List[str] = []
        for piece, sep in pieces:
            translated_piece = (
                self._translate_single_piece(piece, src, tgt) if piece.strip() else piece
            )
            out_parts.append(translated_piece + sep)
        return "".join(out_parts)


class DeepLOnlineTranslator(BaseTranslator):
    """Official DeepL API backend with native HTML tag protection and batch translation."""

    name = "deepl-online"
    is_offline = False
    supports_html_tags = True
    uses_native_batch = True
    max_concurrency = 2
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

                    client_cls = getattr(deepl, "DeepLClient", None)
                    if client_cls is not None:
                        self._client = client_cls(auth_key=self.api_key)
                    else:
                        translator_cls = getattr(deepl, "Translator", None)
                        if translator_cls is not None:
                            self._client = translator_cls(self.api_key)
                        else:
                            self._client = _DeepLRestFallback(auth_key=self.api_key)
                except ImportError:
                    self._client = _DeepLRestFallback(auth_key=self.api_key)
            return self._client

    @staticmethod
    def _is_non_retryable(err: Exception) -> bool:
        if isinstance(err, (ImportError, ValueError)):
            return True
        name = type(err).__name__
        msg = str(err)
        return (
            "Authorization" in name
            or "QuotaExceeded" in name
            or "Authorization" in msg
            or "QuotaExceeded" in msg
        )

    def _build_kwargs(self, source_lang: str, target_lang: str) -> dict:
        src = source_lang.upper()
        tgt = self.TARGET_MAP.get(target_lang.lower(), target_lang.upper())
        kwargs = {"source_lang": src, "target_lang": tgt}
        if self.supports_html_tags:
            kwargs["tag_handling"] = "html"
        return kwargs

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            return text
        client = self._get_client()
        kwargs = self._build_kwargs(source_lang, target_lang)

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                res = client.translate_text(text, **kwargs)
                return getattr(res, "text", str(res))
            except Exception as err:
                if self._is_non_retryable(err):
                    raise RuntimeError(f"DeepL translation error: {err}") from err
                last_err = err
                if attempt < self.max_retries - 1:
                    time.sleep(1.5 * (2 ** attempt))

        raise RuntimeError(
            f"DeepL translation failed after {self.max_retries} attempts: {last_err}"
        )

    def translate_batch(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        if not texts:
            return []
        non_empty_indices = [i for i, t in enumerate(texts) if t and t.strip()]
        if not non_empty_indices:
            return list(texts)

        client = self._get_client()
        kwargs = self._build_kwargs(source_lang, target_lang)
        outputs = list(texts)

        for start in range(0, len(non_empty_indices), 50):
            slice_indices = non_empty_indices[start : start + 50]
            batch_payload = [texts[i] for i in slice_indices]

            last_err: Optional[Exception] = None
            results = None
            for attempt in range(self.max_retries):
                try:
                    results = client.translate_text(batch_payload, **kwargs)
                    break
                except Exception as err:
                    if self._is_non_retryable(err):
                        raise RuntimeError(f"DeepL batch translation error: {err}") from err
                    last_err = err
                    if attempt < self.max_retries - 1:
                        time.sleep(1.5 * (2 ** attempt))

            if results is None:
                raise RuntimeError(
                    f"DeepL batch translation failed after {self.max_retries} attempts: {last_err}"
                )

            if not isinstance(results, list):
                results = [results]
            for idx, item in zip(slice_indices, results):
                outputs[idx] = getattr(item, "text", str(item))

        return outputs
