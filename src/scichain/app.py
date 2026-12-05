"""Local Streamlit Web UI for SciChain Translator (Hybrid 1-to-5 Hop Scientific Back-Translation)."""

import difflib
import html
import importlib.util
import json
import os
from pathlib import Path
from typing import Tuple
import pandas as pd
import streamlit as st

from scichain.engine import (
    ArgosTranslator,
    DeepLOnlineTranslator,
    GoogleOnlineTranslator,
    MockTranslator,
    NLLBOfflineTranslator,
)
from scichain.io_handlers import (
    build_academic_docx,
    dataframe_to_excel_bytes,
    read_pdf_pages,
    translate_docx_in_place,
)
from scichain.languages import SUPPORTED_LANGUAGES
from scichain.masker import ScientificMasker
from scichain.pipeline import SciChainPipeline


DEFAULT_DNT_PATH = Path(__file__).resolve().parents[2] / "config" / "default_dnt_terms.txt"
DEFAULT_CHECKPOINT_DIR = Path(".scichain_checkpoints")

st.set_page_config(
    page_title="SciChain Translator",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 SciChain Translator")
st.caption("Hybrid Offline/Online Multi-Hop Scientific Back-Translation (1 to 5 Intermediate Languages)")


def _get_secret(key: str, default: str = "") -> str:
    """Read a secret from Streamlit Cloud secrets.toml first, then environment variables."""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


# Optional access-code gate when deployed online (set SCICHAIN_ACCESS_CODE in Secrets)
_REQUIRED_ACCESS_CODE = _get_secret("SCICHAIN_ACCESS_CODE")
if _REQUIRED_ACCESS_CODE:
    if not st.session_state.get("scichain_authenticated", False):
        st.info("This SciChain Translator instance is private. Enter the access code to continue.")
        entered_code = st.text_input("Access Code", type="password")
        if st.button("Unlock", type="primary"):
            if entered_code.strip() == _REQUIRED_ACCESS_CODE:
                st.session_state["scichain_authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid access code.")
        st.stop()


@st.cache_resource(show_spinner=False)
def get_cached_masker(
    custom_dnt_tuple: Tuple[str, ...],
    dnt_file_str: str,
    use_scispacy: bool,
) -> ScientificMasker:
    return ScientificMasker(
        custom_dnt_terms=list(custom_dnt_tuple),
        dnt_file=Path(dnt_file_str) if dnt_file_str else None,
        use_scispacy=use_scispacy,
    )


@st.cache_resource(show_spinner=False)
def get_cached_argos_translator() -> ArgosTranslator:
    return ArgosTranslator(auto_install=True)


@st.cache_resource(show_spinner=False)
def get_cached_nllb_translator(model_dir: str) -> NLLBOfflineTranslator:
    return NLLBOfflineTranslator(model_dir=model_dir or None)


def _has_google_cloud_sdk() -> bool:
    try:
        return (
            importlib.util.find_spec("google.cloud.translate_v2") is not None
            or bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))
        )
    except Exception:
        return bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))


def render_word_diff_html(source: str, target: str) -> str:
    """Render an inline word-level diff between original and back-translated English."""
    src_words = source.split()
    tgt_words = target.split()
    matcher = difflib.SequenceMatcher(None, src_words, tgt_words)
    parts = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(" ".join(src_words[i1:i2])))
        elif tag == "delete":
            deleted = html.escape(" ".join(src_words[i1:i2]))
            parts.append(
                f"<span style='background:#fee2e2;color:#991b1b;text-decoration:line-through;"
                f"padding:1px 4px;border-radius:3px;'>{deleted}</span>"
            )
        elif tag == "insert":
            inserted = html.escape(" ".join(tgt_words[j1:j2]))
            parts.append(
                f"<span style='background:#dcfce7;color:#166534;padding:1px 4px;"
                f"border-radius:3px;'>{inserted}</span>"
            )
        elif tag == "replace":
            deleted = html.escape(" ".join(src_words[i1:i2]))
            inserted = html.escape(" ".join(tgt_words[j1:j2]))
            parts.append(
                f"<span style='background:#fee2e2;color:#991b1b;text-decoration:line-through;"
                f"padding:1px 4px;border-radius:3px;'>{deleted}</span> "
                f"<span style='background:#dcfce7;color:#166534;padding:1px 4px;"
                f"border-radius:3px;'>{inserted}</span>"
            )
    return f"<div style='line-height:1.8;font-size:1rem;'>{' '.join(parts)}</div>"


with st.sidebar:
    st.header("1. Translation Engine")
    deepl_env_key = _get_secret("DEEPL_API_KEY")
    backend_options = [
        "Online — DeepL API (High Authenticity + HTML Lock)",
        "Online — Google Translate (Throttled Web)",
    ]
    if _has_google_cloud_sdk():
        backend_options.append("Online — Google Cloud Translate (Official API)")
    backend_options.extend([
        "Offline — Argos Translate (Local)",
        "Offline — Meta NLLB-200 (Direct CTranslate2)",
        "Dry-Run — Mock Engine (Instant Test)",
    ])

    default_backend_idx = (
        0 if deepl_env_key else backend_options.index("Offline — Argos Translate (Local)")
    )
    backend_choice = st.radio(
        "Select Backend Mode",
        options=backend_options,
        index=default_backend_idx,
    )

    deepl_key = deepl_env_key
    google_delay = 0.6
    nllb_model_dir = ""
    if "DeepL" in backend_choice:
        if deepl_env_key:
            st.caption("DeepL API key loaded from server secrets (optional override below).")
        user_deepl_key = st.text_input("DeepL API Key", type="password")
        if user_deepl_key.strip():
            deepl_key = user_deepl_key.strip()
    elif "Google Translate" in backend_choice:
        google_delay = st.slider("Throttle delay (sec/request)", 0.2, 3.0, 0.6, 0.1)
    elif "NLLB-200" in backend_choice:
        nllb_model_dir = st.text_input(
            "NLLB-200 CTranslate2 Model Directory",
            placeholder="e.g. models/nllb-200-distilled-600M-ct2",
        )

    st.divider()
    st.header("2. Language Chain (1–5 Hops)")
    num_hops = st.slider("Number of intermediate languages", min_value=1, max_value=5, value=3)
    lang_codes = list(SUPPORTED_LANGUAGES.keys())
    default_picks = ["fr", "de", "es", "it", "pt"]

    selected_chain = []
    for i in range(num_hops):
        default_idx = lang_codes.index(default_picks[i])
        pick = st.selectbox(
            f"Hop {i + 1} Language",
            options=lang_codes,
            index=default_idx,
            format_func=lambda code: f"{SUPPORTED_LANGUAGES[code]} ({code.upper()})",
            key=f"hop_lang_{i}",
        )
        selected_chain.append(pick)

    route_display = " → ".join(["EN"] + [c.upper() for c in selected_chain] + ["EN"])
    st.info(f"**Active Route:** {route_display}")

    if "Argos" in backend_choice:
        with st.expander("📦 Offline Model Manager (Pre-Download)", expanded=False):
            argos_mgr = get_cached_argos_translator()
            try:
                installed_pairs = argos_mgr.get_installed_pairs(force_refresh=True)
                hop_list = ["en"] + selected_chain + ["en"]
                for i in range(len(hop_list) - 1):
                    s_code, t_code = hop_list[i], hop_list[i + 1]
                    if (s_code, t_code) in installed_pairs:
                        st.caption(f"✅ {s_code.upper()} → {t_code.upper()} installed locally")
                    elif s_code != "en" and t_code != "en" and (s_code, "en") in installed_pairs and ("en", t_code) in installed_pairs:
                        st.caption(f"✅ {s_code.upper()} → {t_code.upper()} ready (via EN pivot)")
                    else:
                        st.caption(f"⬇️ {s_code.upper()} → {t_code.upper()} not yet downloaded")

                dl_langs = st.multiselect(
                    "Languages to pre-download (saved permanently in models/argos)",
                    options=lang_codes,
                    default=list(dict.fromkeys(selected_chain)),
                    format_func=lambda code: f"{SUPPORTED_LANGUAGES[code]} ({code.upper()})",
                )
                if st.button("⬇️ Pre-Download Selected Offline Languages"):
                    if not dl_langs:
                        st.warning("Select at least one language.")
                    else:
                        dl_status = st.empty()
                        argos_mgr.download_languages(
                            dl_langs,
                            status_callback=lambda msg: dl_status.info(msg),
                        )
                        dl_status.success("Offline models downloaded and ready for anytime use!")
            except Exception as exc:
                st.caption(f"Offline manager unavailable: {exc}")

    st.divider()
    st.header("3. Scientific Term Protection")
    use_scispacy = st.checkbox("Use scispaCy NER (if installed)", value=True)
    custom_dnt_raw = st.text_area(
        "Extra Do-Not-Translate Terms (one per line)",
        placeholder="e.g.\nSimvastatin\n6GU2\nAzadirachta indica",
        height=100,
    )
    custom_dnt = tuple(line.strip() for line in custom_dnt_raw.splitlines() if line.strip())

    st.divider()
    st.header("4. Academic DOCX Formatting")
    doc_author = st.text_input("Author Metadata (leave blank for anonymous marking)", value="")
    doc_page_size = st.selectbox("DOCX Page Size", options=["A4", "LETTER"], index=0)


masker = get_cached_masker(
    custom_dnt_tuple=custom_dnt,
    dnt_file_str=str(DEFAULT_DNT_PATH) if DEFAULT_DNT_PATH.exists() else "",
    use_scispacy=use_scispacy,
)

if masker.scispacy_active:
    st.sidebar.success("scispaCy NER: Active")
else:
    st.sidebar.caption("scispaCy NER: Not installed (using DNT + YAML Regex layers)")


def make_translator():
    if "Argos" in backend_choice:
        return get_cached_argos_translator()
    if "NLLB-200" in backend_choice:
        return get_cached_nllb_translator(nllb_model_dir)
    if "Google Cloud" in backend_choice:
        return GoogleOnlineTranslator(delay_seconds=0.1, use_official_api=True)
    if "Google Translate" in backend_choice:
        return GoogleOnlineTranslator(delay_seconds=google_delay, use_official_api=False)
    if "DeepL" in backend_choice:
        return DeepLOnlineTranslator(api_key=deepl_key)
    return MockTranslator()


tab_text, tab_preview, tab_batch = st.tabs([
    "📝 Single Text / Document",
    "🔍 Mask Preview & Route Inspector",
    "📂 Bulk File (CSV / XLSX / TXT / DOCX / PDF)",
])

SAMPLE_TEXT = (
    "The methanolic leaf extract of Azadirachta indica at 100 mg/kg significantly "
    "inhibited Mycobacterium tuberculosis (p < 0.05) compared to the C6H12O6 control "
    "and 2-acetoxybenzoic acid standard (Smith et al., 2024). Uptake of 18F-FDG "
    "was evaluated at 37 °C."
)

with tab_text:
    input_text = st.text_area("Enter English Scientific Text", value=SAMPLE_TEXT, height=180)
    show_hops = st.checkbox("Record & display intermediate language hops", value=True)

    est_chars = len(input_text) * (len(selected_chain) + 1)
    st.caption(
        f"Estimated translation volume: **{len(input_text):,} chars × {len(selected_chain) + 1} hops "
        f"= {est_chars:,} total chars**"
    )

    if st.button("Run Multi-Hop Translation", type="primary"):
        try:
            translator = make_translator()
            pipeline = SciChainPipeline(translator=translator, masker=masker)
            status_box = st.empty()
            progress_bar = st.progress(0.0, text="Preparing translation chain...")

            def _cb(done, total):
                progress_bar.progress(
                    min(1.0, done / max(1, total)),
                    text=f"Processed chunk {done}/{total}",
                )

            def _status_cb(msg: str):
                status_box.info(msg)

            result = pipeline.translate_document(
                input_text,
                chain=selected_chain,
                record_hops=show_hops,
                progress_callback=_cb,
                status_callback=_status_cb,
            )
            progress_bar.empty()
            status_box.empty()

            st.session_state["last_single_result"] = {
                "source_text": input_text,
                "result": result,
                "show_hops": show_hops,
            }
        except Exception as exc:
            st.error(f"Error: {exc}")

    single_state = st.session_state.get("last_single_result")
    if single_state:
        result = single_state["result"]
        orig_text = single_state["source_text"]
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original English")
            st.write(orig_text)
        with col2:
            st.subheader("Back-Translated English")
            st.write(result["final_text"])

        with st.expander("QA Diff Viewer (Original vs. Back-Translated)", expanded=True):
            st.markdown(
                render_word_diff_html(orig_text, result["final_text"]),
                unsafe_allow_html=True,
            )

        st.subheader("QA Summary")
        st.json(result["qa_summary"])
        s_dl1, s_dl2 = st.columns(2)
        with s_dl1:
            st.download_button(
                "Download Clean Academic DOCX",
                data=build_academic_docx(
                    result["final_text"],
                    author=doc_author,
                    page_size=doc_page_size,
                ),
                file_name="scichain_academic_output.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        with s_dl2:
            st.download_button(
                "Download QA Audit Report (JSON)",
                data=json.dumps(result["qa_summary"], indent=2).encode("utf-8"),
                file_name="scichain_qa_report.json",
                mime="application/json",
            )

        if single_state["show_hops"] and result["segments"]:
            with st.expander("View Hop-by-Hop Trace"):
                for seg_i, seg in enumerate(result["segments"], start=1):
                    st.markdown(f"**Chunk {seg_i} Masked Input:** `{seg.masked_input}`")
                    for h in seg.hops:
                        badge = "✅" if h.validation.is_valid else "⚠️"
                        st.markdown(
                            f"{badge} **Hop {h.hop_index} ({h.source_lang.upper()} → {h.target_lang.upper()}):** "
                            f"{h.masked_output}"
                        )

with tab_preview:
    preview_input = st.text_area(
        "Paste text to inspect detected scientific terms and route before translating",
        value=SAMPLE_TEXT,
        height=150,
        key="preview_area",
    )
    mask_res = masker.mask(preview_input)

    st.subheader("Highlighted Scientific Entities (Dry Run)")
    st.markdown(
        masker.render_highlighted_html(preview_input, mask_res.entities),
        unsafe_allow_html=True,
    )

    st.subheader("Masked Payload Sent to Translators")
    st.code(mask_res.masked_text, language="text")

    if mask_res.entities:
        st.subheader(f"Locked Scientific Entities ({len(mask_res.entities)})")
        ent_df = pd.DataFrame([
            {
                "Placeholder": e.placeholder,
                "Original Term": e.original,
                "Category": e.category,
            }
            for e in mask_res.entities
        ])
        st.dataframe(ent_df, use_container_width=True, hide_index=True)
    else:
        st.info("No scientific entities detected in the current text.")

    st.divider()
    st.subheader("Route Inspector")
    try:
        preview_translator = (
            MockTranslator()
            if ("DeepL" in backend_choice and not deepl_key)
            else make_translator()
        )
        preview_pipeline = SciChainPipeline(translator=preview_translator, masker=masker)
        route_info = preview_pipeline.inspect_route(selected_chain, texts=[preview_input])
        if route_info["has_pivoted_hops"]:
            st.warning(
                "One or more Argos hops may pivot through English internally. "
                "Consider Meta NLLB-200 for direct offline non-English hops."
            )
        hop_df = pd.DataFrame(route_info["hops"])
        st.dataframe(hop_df, use_container_width=True, hide_index=True)
        vol = route_info["volume"]
        st.caption(
            f"Estimated volume: **{vol['source_chars']:,}** chars × **{vol['total_hops']}** hops = "
            f"**{vol['estimated_total_chars']:,}** chars"
        )
    except Exception as exc:
        st.error(f"Route validation error: {exc}")

with tab_batch:
    uploaded = st.file_uploader(
        "Upload a file for high-volume back-translation",
        type=["csv", "xlsx", "txt", "docx", "pdf"],
    )

    if uploaded is not None:
        ext = Path(uploaded.name).suffix.lower()
        stem = Path(uploaded.name).stem
        default_ckpt = str(DEFAULT_CHECKPOINT_DIR / f"{stem}.db")
        checkpoint_path_str = st.text_input(
            "Persistent SQLite Checkpoint Path (enables crash recovery & Online → Offline resume)",
            value=default_ckpt,
        )
        ckpt_path = Path(checkpoint_path_str) if checkpoint_path_str.strip() else None

        if ext in {".csv", ".xlsx"}:
            df = pd.read_csv(uploaded) if ext == ".csv" else pd.read_excel(uploaded)
            st.write(f"Loaded **{len(df)} rows** and **{len(df.columns)} columns**.")
            target_col = st.selectbox("Select text column to translate", options=list(df.columns))
            include_hops = st.checkbox("Include hop-by-hop columns in exported file", value=False)

            rows_preview = df[target_col].fillna("").astype(str).tolist()
            total_src_chars = sum(len(r) for r in rows_preview)
            st.caption(
                f"Estimated API volume: **{total_src_chars:,}** source chars × "
                f"**{len(selected_chain) + 1}** hops = "
                f"**{total_src_chars * (len(selected_chain) + 1):,}** total chars"
            )

            if st.button("Start / Resume Bulk Tabular Translation", type="primary"):
                try:
                    translator = make_translator()
                    pipeline = SciChainPipeline(translator=translator, masker=masker)
                    status_box = st.empty()
                    progress_bar = st.progress(0.0, text="Starting batch run...")

                    def _batch_cb(done, total):
                        progress_bar.progress(
                            min(1.0, done / max(1, total)),
                            text=f"Row {done}/{total}",
                        )

                    res = pipeline.translate_batch(
                        rows_preview,
                        chain=selected_chain,
                        checkpoint_db=ckpt_path,
                        progress_callback=_batch_cb,
                        record_hops=include_hops,
                        status_callback=lambda msg: status_box.info(msg),
                    )

                    progress_bar.empty()
                    status_box.empty()
                    if include_hops and "hop_columns" in res:
                        for col_name, col_vals in res["hop_columns"].items():
                            df[col_name] = col_vals
                    df[f"{target_col}_scichain"] = res["outputs"]
                    flagged_set = set(res["flagged_row_indices"])
                    neg_set = set(res["negation_drift_row_indices"])
                    df["scichain_flagged"] = [i in flagged_set for i in range(len(rows_preview))]
                    df["scichain_negation_drift"] = [i in neg_set for i in range(len(rows_preview))]

                    st.session_state["last_batch_output"] = {
                        "filename": uploaded.name,
                        "kind": "tabular",
                        "qa_summary": res["qa_summary"],
                        "preview_df": df.head(20),
                        "csv_bytes": df.to_csv(index=False).encode("utf-8"),
                        "xlsx_bytes": dataframe_to_excel_bytes(df),
                        "qa_bytes": json.dumps(res["qa_summary"], indent=2).encode("utf-8"),
                        "stem": stem,
                    }
                except Exception as exc:
                    st.error(
                        f"Batch interrupted: {exc}. "
                        f"Completed rows are saved in `{checkpoint_path_str}` — switch backend or resume later."
                    )

        elif ext == ".txt":
            raw_text = uploaded.read().decode("utf-8")
            st.write(f"Loaded **{len(raw_text):,} characters**.")
            if st.button("Translate TXT File", type="primary"):
                try:
                    translator = make_translator()
                    pipeline = SciChainPipeline(translator=translator, masker=masker)
                    status_box = st.empty()
                    progress_bar = st.progress(0.0, text="Preparing TXT translation...")

                    def _txt_cb(done, total):
                        progress_bar.progress(
                            min(1.0, done / max(1, total)),
                            text=f"Chunk {done}/{total}",
                        )

                    res = pipeline.translate_document(
                        raw_text,
                        chain=selected_chain,
                        record_hops=False,
                        progress_callback=_txt_cb,
                        status_callback=lambda msg: status_box.info(msg),
                    )
                    progress_bar.empty()
                    status_box.empty()
                    st.session_state["last_batch_output"] = {
                        "filename": uploaded.name,
                        "kind": "txt",
                        "qa_summary": res["qa_summary"],
                        "txt_bytes": res["final_text"].encode("utf-8"),
                        "docx_bytes": build_academic_docx(
                            res["final_text"],
                            title=stem,
                            author=doc_author,
                            page_size=doc_page_size,
                        ),
                        "qa_bytes": json.dumps(res["qa_summary"], indent=2).encode("utf-8"),
                        "stem": stem,
                    }
                except Exception as exc:
                    st.error(f"TXT error: {exc}")

        elif ext == ".docx":
            raw_bytes = uploaded.read()
            st.write(
                f"Loaded DOCX file (**{len(raw_bytes):,} bytes**; preserves paragraph styles, "
                "italics, subscripts & tables)."
            )
            if st.button("Translate DOCX File", type="primary"):
                try:
                    translator = make_translator()
                    pipeline = SciChainPipeline(translator=translator, masker=masker)
                    status_box = st.empty()
                    progress_bar = st.progress(0.0, text="Preparing DOCX translation...")

                    def _docx_cb(done, total):
                        progress_bar.progress(
                            min(1.0, done / max(1, total)),
                            text=f"Paragraph {done}/{total}",
                        )

                    out_bytes, res = translate_docx_in_place(
                        raw_bytes,
                        translate_texts_fn=lambda texts: pipeline.translate_batch(
                            texts,
                            chain=selected_chain,
                            checkpoint_db=ckpt_path,
                            progress_callback=_docx_cb,
                            status_callback=lambda msg: status_box.info(msg),
                        ),
                        title=stem,
                        author=doc_author,
                    )
                    progress_bar.empty()
                    status_box.empty()
                    st.session_state["last_batch_output"] = {
                        "filename": uploaded.name,
                        "kind": "docx",
                        "qa_summary": res["qa_summary"],
                        "docx_bytes": out_bytes,
                        "qa_bytes": json.dumps(res["qa_summary"], indent=2).encode("utf-8"),
                        "stem": stem,
                    }
                except Exception as exc:
                    st.error(f"DOCX error: {exc}")

        elif ext == ".pdf":
            raw_bytes = uploaded.read()
            try:
                pages = read_pdf_pages(raw_bytes)
                non_empty_chars = sum(len(p) for p in pages)
                st.write(
                    f"Loaded PDF (**{len(pages)} page(s)**, **{non_empty_chars:,} extracted characters**)."
                )
                st.caption(
                    f"Estimated API volume: **{non_empty_chars:,}** chars × "
                    f"**{len(selected_chain) + 1}** hops = "
                    f"**{non_empty_chars * (len(selected_chain) + 1):,}** total chars"
                )
                if non_empty_chars == 0:
                    st.warning(
                        "No selectable text was found in this PDF (it may be a scanned image PDF)."
                    )
                elif st.button("Translate PDF File", type="primary"):
                    translator = make_translator()
                    pipeline = SciChainPipeline(translator=translator, masker=masker)
                    status_box = st.empty()
                    progress_bar = st.progress(0.0, text="Translating PDF pages...")

                    def _pdf_cb(done, total):
                        progress_bar.progress(
                            min(1.0, done / max(1, total)),
                            text=f"Page {done}/{total}",
                        )

                    res = pipeline.translate_batch(
                        pages,
                        chain=selected_chain,
                        checkpoint_db=ckpt_path,
                        progress_callback=_pdf_cb,
                        status_callback=lambda msg: status_box.info(msg),
                    )
                    progress_bar.empty()
                    status_box.empty()

                    joined_txt = "\n\n".join(p for p in res["outputs"] if p and p.strip())
                    docx_bytes = build_academic_docx(
                        joined_txt,
                        title=stem,
                        author=doc_author,
                        page_size=doc_page_size,
                    )
                    st.session_state["last_batch_output"] = {
                        "filename": uploaded.name,
                        "kind": "pdf",
                        "qa_summary": res["qa_summary"],
                        "txt_bytes": joined_txt.encode("utf-8"),
                        "docx_bytes": docx_bytes,
                        "qa_bytes": json.dumps(res["qa_summary"], indent=2).encode("utf-8"),
                        "stem": stem,
                    }
            except Exception as exc:
                st.error(f"PDF error: {exc}")

        batch_state = st.session_state.get("last_batch_output")
        if batch_state and batch_state.get("filename") == uploaded.name:
            st.success("Translation complete!")
            st.json(batch_state["qa_summary"])
            b_stem = batch_state["stem"]
            kind = batch_state["kind"]

            if kind == "tabular":
                st.dataframe(batch_state["preview_df"], use_container_width=True)
                dl_col1, dl_col2, dl_col3 = st.columns(3)
                with dl_col1:
                    st.download_button(
                        "Download Translated CSV",
                        data=batch_state["csv_bytes"],
                        file_name=f"scichain_{b_stem}.csv",
                        mime="text/csv",
                    )
                with dl_col2:
                    st.download_button(
                        "Download Translated XLSX",
                        data=batch_state["xlsx_bytes"],
                        file_name=f"scichain_{b_stem}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
                with dl_col3:
                    st.download_button(
                        "Download QA Report (JSON)",
                        data=batch_state["qa_bytes"],
                        file_name=f"scichain_{b_stem}_qa.json",
                        mime="application/json",
                    )
            elif kind == "txt":
                dl_col1, dl_col2, dl_col3 = st.columns(3)
                with dl_col1:
                    st.download_button(
                        "Download Translated TXT",
                        data=batch_state["txt_bytes"],
                        file_name=f"scichain_{uploaded.name}",
                        mime="text/plain",
                    )
                with dl_col2:
                    st.download_button(
                        "Download Clean Academic DOCX",
                        data=batch_state["docx_bytes"],
                        file_name=f"scichain_{b_stem}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                with dl_col3:
                    st.download_button(
                        "Download QA Report (JSON)",
                        data=batch_state["qa_bytes"],
                        file_name=f"scichain_{b_stem}_qa.json",
                        mime="application/json",
                    )
            elif kind == "docx":
                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        "Download Translated DOCX",
                        data=batch_state["docx_bytes"],
                        file_name=f"scichain_{uploaded.name}",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                with dl_col2:
                    st.download_button(
                        "Download QA Report (JSON)",
                        data=batch_state["qa_bytes"],
                        file_name=f"scichain_{b_stem}_qa.json",
                        mime="application/json",
                    )
            elif kind == "pdf":
                pcol1, pcol2, pcol3 = st.columns(3)
                with pcol1:
                    st.download_button(
                        "Download Translated TXT",
                        data=batch_state["txt_bytes"],
                        file_name=f"scichain_{b_stem}.txt",
                        mime="text/plain",
                    )
                with pcol2:
                    st.download_button(
                        "Download Translated DOCX",
                        data=batch_state["docx_bytes"],
                        file_name=f"scichain_{b_stem}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                with pcol3:
                    st.download_button(
                        "Download QA Report (JSON)",
                        data=batch_state["qa_bytes"],
                        file_name=f"scichain_{b_stem}_qa.json",
                        mime="application/json",
                    )
