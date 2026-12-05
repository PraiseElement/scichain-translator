from pathlib import Path
import sys
import types
import pytest

from scichain.engine.argos_backend import ArgosTranslator
from scichain.engine.base import BaseTranslator
from scichain.engine.online_backend import DeepLOnlineTranslator, GoogleOnlineTranslator
from scichain.masker import ScientificMasker
from scichain.pipeline import SciChainPipeline


def test_deepl_v2_client_single_and_batch(monkeypatch):
    calls = []

    class _FakeTextResult:
        def __init__(self, text: str):
            self.text = text

        def __str__(self):
            return self.text

    class _FakeDeepLClient:
        def __init__(self, auth_key: str):
            self.auth_key = auth_key

        def translate_text(self, text, **kwargs):
            calls.append((text, kwargs))
            if isinstance(text, list):
                return [_FakeTextResult(t) for t in text]
            return _FakeTextResult(text)

    # Simulate deepl 2.0.0: has DeepLClient, NO Translator attribute
    fake_deepl = types.ModuleType("deepl")
    fake_deepl.DeepLClient = _FakeDeepLClient
    monkeypatch.setitem(sys.modules, "deepl", fake_deepl)

    t = DeepLOnlineTranslator(api_key="test-key:fx")
    assert t.uses_native_batch is True
    assert t.translate("Hello <span translate='no'>ZXTERM001XZ</span>", "en", "fr") == (
        "Hello <span translate='no'>ZXTERM001XZ</span>"
    )
    assert calls[-1][1]["tag_handling"] == "html"
    assert calls[-1][1]["source_lang"] == "EN"
    assert calls[-1][1]["target_lang"] == "FR"

    batch_out = t.translate_batch(["Row 1", "   ", "Row 2"], "en", "de")
    assert batch_out == ["Row 1", "   ", "Row 2"]
    assert calls[-1][0] == ["Row 1", "Row 2"]
    assert calls[-1][1]["target_lang"] == "DE"


def test_deepl_v1_translator_fallback(monkeypatch):
    class _FakeV1Translator:
        def __init__(self, api_key: str):
            self.api_key = api_key

        def translate_text(self, text, **kwargs):
            return f"v1:{text}"

    fake_deepl = types.ModuleType("deepl")
    fake_deepl.Translator = _FakeV1Translator
    monkeypatch.setitem(sys.modules, "deepl", fake_deepl)

    t = DeepLOnlineTranslator(api_key="v1-key:fx")
    assert t.translate("Hello", "en", "fr") == "v1:Hello"


def test_deepl_rest_fallback_when_package_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "deepl", None)

    captured = {}

    class _FakeResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {"translations": [{"text": "Bonjour"}]}

    def _fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeResponse()

    monkeypatch.setattr("scichain.engine.online_backend.requests.post", _fake_post)

    t = DeepLOnlineTranslator(api_key="rest-key:fx")
    assert t.translate("Hello", "en", "fr") == "Bonjour"
    assert captured["url"] == "https://api-free.deepl.com/v2/translate"
    assert captured["headers"]["Authorization"] == "DeepL-Auth-Key rest-key:fx"


def test_google_web_gtx_and_fallback_and_cloud_fast_fail(monkeypatch):
    t_web = GoogleOnlineTranslator(delay_seconds=0.0, use_official_api=False)
    assert t_web.max_concurrency == 1

    class _FakeGtxResp:
        def raise_for_status(self):
            return None

        def json(self):
            return [[["Bonjour ", "Hello ", None, None], ["monde", "world", None, None]]]

    monkeypatch.setattr(
        t_web._session,
        "post",
        lambda *a, **kw: _FakeGtxResp(),
    )
    assert t_web.translate("Hello world", "en", "fr") == "Bonjour monde"

    # Fallback to deep_translator when gtx fails
    def _broken_post(*a, **kw):
        raise ConnectionError("gtx blocked")

    monkeypatch.setattr(t_web._session, "post", _broken_post)

    fake_dt = types.ModuleType("deep_translator")

    class _FakeGoogleTranslator:
        def __init__(self, source, target):
            self.source = source
            self.target = target

        def translate(self, text):
            return f"dt:{text}"

    fake_dt.GoogleTranslator = _FakeGoogleTranslator
    monkeypatch.setitem(sys.modules, "deep_translator", fake_dt)
    assert t_web.translate("Hello", "en", "fr") == "dt:Hello"

    # Cloud API missing package should fail immediately with zero backoff sleeps
    sleep_calls = []
    monkeypatch.setattr("scichain.engine.online_backend.time.sleep", lambda s: sleep_calls.append(s))
    monkeypatch.setitem(sys.modules, "google.cloud", None)
    monkeypatch.setitem(sys.modules, "google.cloud.translate_v2", None)
    t_cloud = GoogleOnlineTranslator(delay_seconds=0.0, use_official_api=True)
    with pytest.raises(RuntimeError, match="google-cloud-translate is not installed"):
        t_cloud.translate("Hello", "en", "fr")
    assert sleep_calls == []


def test_argos_prepare_chain_status_and_installed_cache(monkeypatch):
    calls = {"installed": 0, "download": 0, "warmup": 0, "translate": 0}

    class _FakeInstalledPkg:
        def __init__(self, from_code, to_code):
            self.from_code = from_code
            self.to_code = to_code

    installed_store = [_FakeInstalledPkg("fr", "en")]

    class _FakeAvailPkg:
        def __init__(self, from_code, to_code):
            self.from_code = from_code
            self.to_code = to_code

        def download(self):
            calls["download"] += 1
            return Path(f"{self.from_code}_{self.to_code}.argosmodel")

    fake_pkg_mod = types.ModuleType("argostranslate.package")
    fake_pkg_mod.get_installed_packages = lambda: (calls.__setitem__("installed", calls["installed"] + 1) or list(installed_store))
    fake_pkg_mod.update_package_index = lambda: None
    fake_pkg_mod.get_available_packages = lambda: [_FakeAvailPkg("en", "fr")]

    def _install_from_path(path):
        installed_store.append(_FakeInstalledPkg("en", "fr"))

    fake_pkg_mod.install_from_path = _install_from_path

    fake_tr_mod = types.ModuleType("argostranslate.translate")
    fake_tr_mod.get_translation_from_codes = lambda s, t: calls.__setitem__("warmup", calls["warmup"] + 1)
    fake_tr_mod.translate = lambda text, s, t: (calls.__setitem__("translate", calls["translate"] + 1) or text)

    fake_settings_mod = types.ModuleType("argostranslate.settings")
    fake_settings_mod.beam_size = 4
    fake_settings_mod.intra_threads = 1

    fake_root = types.ModuleType("argostranslate")
    fake_root.package = fake_pkg_mod
    fake_root.translate = fake_tr_mod
    fake_root.settings = fake_settings_mod

    monkeypatch.setitem(sys.modules, "argostranslate", fake_root)
    monkeypatch.setitem(sys.modules, "argostranslate.package", fake_pkg_mod)
    monkeypatch.setitem(sys.modules, "argostranslate.translate", fake_tr_mod)
    monkeypatch.setitem(sys.modules, "argostranslate.settings", fake_settings_mod)

    argos = ArgosTranslator(auto_install=True, beam_size=2)
    statuses = []
    argos.prepare_chain([("en", "fr"), ("fr", "en")], status_callback=statuses.append)

    assert any("Downloading offline Argos model EN → FR" in s for s in statuses)
    assert any("Loading offline model EN → FR" in s for s in statuses)
    assert calls["download"] == 1
    assert calls["warmup"] == 2
    assert fake_settings_mod.beam_size == 2
    assert fake_settings_mod.intra_threads >= 4

    installed_calls_after_prepare = calls["installed"]
    argos.translate("Hello", "en", "fr")
    argos.translate("World", "fr", "en")
    # Cached _installed_pairs means no extra get_installed_packages() disk scans
    assert calls["installed"] == installed_calls_after_prepare
    assert calls["translate"] == 2


def test_pipeline_native_minibatch_and_single_row_retry():
    class _NativeBatchFlakyTranslator(BaseTranslator):
        name = "native-batch-mock"
        is_offline = False
        supports_html_tags = True
        uses_native_batch = True

        def __init__(self):
            self.batch_calls = 0
            self.single_retry_calls = 0

        def translate_batch(self, texts, source_lang, target_lang):
            self.batch_calls += 1
            out = list(texts)
            # On the first hop, drop ZXTERM001XZ from row index 1 only
            if self.batch_calls == 1 and len(out) > 1:
                out[1] = out[1].replace("ZXTERM001XZ", "DROPPED")
            return out

        def translate(self, text, source_lang, target_lang):
            self.single_retry_calls += 1
            return text

    tr = _NativeBatchFlakyTranslator()
    pipeline = SciChainPipeline(translator=tr, masker=ScientificMasker(use_scispacy=False))
    rows = [
        "Glucose C6H12O6 at 37 °C.",
        "NaCl control with C6H12O6.",
        "Azadirachta indica extract.",
    ]
    statuses = []
    res = pipeline.translate_batch(rows, chain=["fr"], status_callback=statuses.append)

    assert res["outputs"] == rows
    assert res["qa_summary"]["parity_pass_rate_pct"] == 100.0
    assert tr.batch_calls == 2  # 2 hops for 1 mini-batch of 3 rows
    assert tr.single_retry_calls == 1  # Only row 1 on hop 1 needed single-row retry
    assert any("Hop 1/2" in s for s in statuses)


def test_argos_pivoted_hop_works_with_auto_install_false(monkeypatch):
    class _FakeInstalledPkg:
        def __init__(self, from_code, to_code):
            self.from_code = from_code
            self.to_code = to_code

    installed_store = [
        _FakeInstalledPkg("en", "fr"),
        _FakeInstalledPkg("fr", "en"),
        _FakeInstalledPkg("en", "de"),
        _FakeInstalledPkg("de", "en"),
    ]
    index_calls = []

    fake_pkg_mod = types.ModuleType("argostranslate.package")
    fake_pkg_mod.get_installed_packages = lambda: list(installed_store)
    fake_pkg_mod.update_package_index = lambda: index_calls.append("called")

    fake_tr_mod = types.ModuleType("argostranslate.translate")
    fake_tr_mod.get_translation_from_codes = lambda s, t: None
    tr_calls = []

    def _fake_translate(text, s, t):
        tr_calls.append((s, t, text))
        if (s, t) == ("fr", "en"):
            return text.replace("ZXTERM001XZ", "ZXTERRM001XZ")
        return f"{s}->{t}:{text}"

    fake_tr_mod.translate = _fake_translate

    fake_settings_mod = types.ModuleType("argostranslate.settings")
    fake_settings_mod.package_dirs = []

    fake_root = types.ModuleType("argostranslate")
    fake_root.package = fake_pkg_mod
    fake_root.translate = fake_tr_mod
    fake_root.settings = fake_settings_mod

    monkeypatch.setitem(sys.modules, "argostranslate", fake_root)
    monkeypatch.setitem(sys.modules, "argostranslate.package", fake_pkg_mod)
    monkeypatch.setitem(sys.modules, "argostranslate.translate", fake_tr_mod)
    monkeypatch.setitem(sys.modules, "argostranslate.settings", fake_settings_mod)

    argos = ArgosTranslator(auto_install=False)
    argos.prepare_chain([("en", "fr"), ("fr", "de"), ("de", "en")])
    # Confirm non-English pivot fr->de normalizes sentinel tokens at EN pivot without network index update
    out = argos.translate("Bonjour ZXTERM001XZ", "fr", "de")
    assert out == "en->de:Bonjour ZXTERM001XZ"
    assert tr_calls[0] == ("fr", "en", "Bonjour ZXTERM001XZ")
    assert tr_calls[1] == ("en", "de", "Bonjour ZXTERM001XZ")
    assert index_calls == []
