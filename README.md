# SciChain Translator

**SciChain Translator** is a hybrid (offline + online) multi-hop back-translation system built for English scientific and technical text. It routes text through **1 to 5 user-selected intermediate languages** and back to English (`EN → L1 → ... → LN → EN`) while locking chemical formulas, IUPAC names, botanical/zoological binomials, SI units, citations, and custom glossary terms so they pass through every hop verbatim.

## Key Features
- **Hybrid Multi-Hop Engine (1–5 Hops):**
  - **Offline (Fast):** `argos-translate` (100% local, zero rate limits, auto-installs missing language packs, flags English-pivoted hops).
  - **Offline (Direct):** Meta **NLLB-200** via `ctranslate2` for direct non-English hops without English pivoting.
  - **Online (Primary):** **DeepL API** with native HTML tag protection (`<span translate="no">...</span>`).
  - **Online (Broad):** **Google Cloud Translate** (official API) or throttled web adapter (`deep-translator`) with thread-safe rate limiting and exponential backoff.
  - **Dry-Run / Mock:** Instant local pipeline verification without internet or model downloads.
- **3-Layer Scientific Entity Masker (`masker.py` + `config/regex_patterns.yaml`):**
  1. Custom Do-Not-Translate (DNT) glossary (`.txt` or `.csv`, default in `config/default_dnt_terms.txt`).
  2. Externalized YAML regex rules (`config/regex_patterns.yaml`) for chemical formulas (`C6H12O6`, `18F-FDG`), IUPAC locants, binomial species names (*Azadirachta indica*, *M. tuberculosis*), SI measurements (`100 mg/kg`, `37 °C`, `p < 0.05`), and citations.
  3. Optional `scispaCy` biomedical NER (`en_ner_bc5cdr_md`) with automatic graceful fallback.
  4. Post-unmasking CJK/ASCII word-boundary spacing restoration.
- **Post-Hop Validator & Semantic QA (`validator.py`):**
  - Normalizes localized digits (Arabic-Indic, Persian, Devanagari, Fullwidth), repairs spacing drift, enforces strict token parity after every hop with targeted retry.
  - Detects negation flips ("did not inhibit" → "inhibited") and low lexical/semantic similarity on high-hop runs.
  - Exports structured QA audit reports (JSON).
- **High-Volume Resilience (`chunker.py`, `checkpoint.py`, `io_handlers.py`):**
  - `spaCy`-backed sentence-safe chunking (`≤ 3,500` chars) with paragraph-preserving reassembly.
  - Bounded `ThreadPoolExecutor` concurrency for online batches.
  - Thread-safe, chain-aware SQLite checkpointing (batched commits + intermediate hop persistence) supporting Online → Offline fallback resume.
  - `.txt`, style-preserving `.docx` (italics, subscripts, superscripts, tables), `.pdf` (page-by-page extraction to `.txt`/`.docx`), `.csv`, and `.xlsx` I/O with optional hop-by-hop columns.
- **Dual Interfaces:** **Typer + Rich CLI** (`src/scichain/cli.py`) and **Streamlit Web UI** (`src/scichain/app.py`) with inline highlighted Mask Preview, Route Inspector, QA Diff Viewer, and persistent checkpoints.

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Run the unit tests
```bash
pytest -v
```

### 3. Launch the Streamlit Web UI
```bash
streamlit run src/scichain/app.py
```

### 4. Use the CLI
```bash
# Dry-run route inspection, volume estimate & entity preview
scichain inspect "Azadirachta indica extract (100 mg/kg) inhibited M. tuberculosis." --chain fr,de,es --backend argos

# Translate text with mock backend and hop trace
scichain translate "Azadirachta indica extract (100 mg/kg) inhibited Mycobacterium tuberculosis with C6H12O6 control." --chain fr,de,es --backend mock --show-hops

# Batch translate CSV/XLSX with persistent SQLite checkpoint, hop columns & QA report
scichain batch data.csv output.xlsx --column abstract --chain fr,de,es --backend google --checkpoint run.db --include-hops --qa-report qa.json
```
