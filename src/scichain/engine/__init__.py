"""Translation backend adapters (Offline Argos, Offline NLLB-200, Online Google/DeepL, Mock)."""

from scichain.engine.base import BaseTranslator, RouteHopInfo
from scichain.engine.mock_backend import MockTranslator
from scichain.engine.argos_backend import ArgosTranslator
from scichain.engine.online_backend import GoogleOnlineTranslator, DeepLOnlineTranslator
from scichain.engine.nllb_backend import NLLBOfflineTranslator

__all__ = [
    "BaseTranslator",
    "RouteHopInfo",
    "MockTranslator",
    "ArgosTranslator",
    "NLLBOfflineTranslator",
    "GoogleOnlineTranslator",
    "DeepLOnlineTranslator",
]
