"""Offline direct multi-hop backend powered by Meta NLLB-200 via CTranslate2."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scichain.engine.base import BaseTranslator, RouteHopInfo


FLORES200_CODES: Dict[str, str] = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "tr": "tur_Latn",
    "sv": "swe_Latn",
    "hi": "hin_Deva",
}


class NLLBOfflineTranslator(BaseTranslator):
    """Offline direct-hop translator using Meta NLLB-200 converted to CTranslate2 format."""

    name = "nllb200-offline"
    is_offline = True
    supports_html_tags = False
    uses_native_batch = True
    max_concurrency = 1
    supported_languages = set(FLORES200_CODES.keys())

    def __init__(
        self,
        model_dir: Optional[str] = None,
        sp_model_path: Optional[str] = None,
        device: str = "auto",
        compute_type: str = "default",
        beam_size: int = 4,
        batch_size: int = 16,
    ):
        self.model_dir = Path(model_dir) if model_dir else None
        self.sp_model_path = Path(sp_model_path) if sp_model_path else None
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.batch_size = batch_size
        self._translator = None
        self._sp = None

    def _load(self):
        if self._translator is not None and self._sp is not None:
            return

        if not self.model_dir or not self.model_dir.exists():
            raise RuntimeError(
                "NLLB-200 CTranslate2 model directory not found. "
                "Provide --nllb-model-dir pointing to a converted CTranslate2 NLLB-200 model."
            )

        try:
            import ctranslate2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ctranslate2 is not installed. Run: pip install ctranslate2"
            ) from exc

        try:
            import sentencepiece as spm  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sentencepiece is not installed. Run: pip install sentencepiece"
            ) from exc

        sp_path = self.sp_model_path or (self.model_dir / "sentencepiece.bpe.model")
        if not sp_path.exists():
            raise RuntimeError(
                f"SentencePiece model not found at {sp_path}. Provide sp_model_path."
            )

        self._translator = ctranslate2.Translator(
            str(self.model_dir),
            device=self.device,
            compute_type=self.compute_type,
        )
        self._sp = spm.SentencePieceProcessor()
        self._sp.load(str(sp_path))

    @staticmethod
    def _to_flores(lang_code: str) -> str:
        code = FLORES200_CODES.get(lang_code.lower())
        if not code:
            raise ValueError(f"Unsupported NLLB-200 language code: '{lang_code}'")
        return code

    def translate_batch(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        if not texts:
            return []
        self._load()
        src_flores = self._to_flores(source_lang)
        tgt_flores = self._to_flores(target_lang)

        tokenized_batch = [
            [src_flores] + self._sp.encode(t, out_type=str) + ["</s>"]
            for t in texts
        ]
        target_prefixes = [[tgt_flores] for _ in texts]

        results = self._translator.translate_batch(
            tokenized_batch,
            target_prefix=target_prefixes,
            beam_size=self.beam_size,
            max_batch_size=self.batch_size,
        )

        decoded: List[str] = []
        for res in results:
            tokens = res.hypotheses[0]
            if tokens and tokens[0] == tgt_flores:
                tokens = tokens[1:]
            decoded.append(self._sp.decode(tokens))
        return decoded

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        return self.translate_batch([text], source_lang, target_lang)[0]

    def inspect_route_details(self, hop_pairs: List[Tuple[str, str]]) -> List[RouteHopInfo]:
        return [
            RouteHopInfo(
                source_lang=src,
                target_lang=tgt,
                mode="direct",
                note=(
                    f"{src.upper()} -> {tgt.upper()} "
                    f"(Direct offline NLLB-200: {self._to_flores(src)} -> {self._to_flores(tgt)})"
                ),
            )
            for src, tgt in hop_pairs
        ]
