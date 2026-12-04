"""Deterministic offline mock backend for dry-run testing without model downloads."""

from scichain.engine.base import BaseTranslator


class MockTranslator(BaseTranslator):
    """Simulates multi-hop translation while keeping placeholders intact."""

    name = "mock-dry-run"
    is_offline = True

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if target_lang == "en":
            # Strip previous mock tags on final return to English
            cleaned = text
            while cleaned.startswith("[") and "] " in cleaned:
                cleaned = cleaned.split("] ", 1)[1]
            return cleaned
        return f"[{target_lang.upper()}] {text}"
