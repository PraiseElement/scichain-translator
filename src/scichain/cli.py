"""Command-line interface for SciChain Translator (Typer + Rich)."""

import json
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from scichain.engine import (
    ArgosTranslator,
    DeepLOnlineTranslator,
    GoogleOnlineTranslator,
    MockTranslator,
    NLLBOfflineTranslator,
)
from scichain.io_handlers import (
    build_academic_docx,
    read_pdf_pages,
    read_tabular,
    read_text_file,
    translate_docx_in_place,
    write_tabular,
    write_text_file,
)
from scichain.languages import SUPPORTED_LANGUAGES
from scichain.masker import ScientificMasker
from scichain.pipeline import SciChainPipeline
from scichain.validator import export_qa_report


DEFAULT_DNT_PATH = Path(__file__).resolve().parents[2] / "config" / "default_dnt_terms.txt"

app = typer.Typer(
    name="scichain",
    help="SciChain Translator: Hybrid 1-to-5 hop scientific back-translation CLI.",
    add_completion=False,
)
console = Console()


def build_translator(
    backend: str,
    deepl_key: Optional[str] = None,
    nllb_model_dir: Optional[str] = None,
    google_delay: float = 0.6,
):
    backend = backend.lower().strip()
    if backend == "argos":
        return ArgosTranslator(auto_install=True)
    if backend == "nllb":
        return NLLBOfflineTranslator(model_dir=nllb_model_dir)
    if backend == "google":
        return GoogleOnlineTranslator(delay_seconds=google_delay, use_official_api=False)
    if backend == "google-cloud":
        return GoogleOnlineTranslator(delay_seconds=google_delay, use_official_api=True)
    if backend == "deepl":
        if not deepl_key:
            raise ValueError("--deepl-key is required when using --backend deepl")
        return DeepLOnlineTranslator(api_key=deepl_key)
    if backend == "mock":
        return MockTranslator()
    raise ValueError(
        f"Unknown backend '{backend}'. Choose from: argos, nllb, google, google-cloud, deepl, mock"
    )


def _parse_chain(chain_str: str):
    return [c.strip() for c in chain_str.split(",") if c.strip()]


@app.command("download-models")
def download_models(
    langs: Optional[str] = typer.Option(
        None,
        "--langs",
        help="Comma-separated language codes to pre-download for offline Argos use (e.g. fr,de,es)",
    ),
    all_langs: bool = typer.Option(
        False,
        "--all",
        help="Pre-download offline Argos packs for all 15 supported languages.",
    ),
):
    """Pre-download offline Argos Translate models persistently for anytime offline use."""
    if not all_langs and not langs:
        raise typer.BadParameter("Specify --langs (e.g. --langs fr,de,es) or --all.")

    target_langs = list(SUPPORTED_LANGUAGES.keys()) if all_langs else _parse_chain(langs or "")
    for code in target_langs:
        if code.lower() not in SUPPORTED_LANGUAGES:
            raise typer.BadParameter(
                f"Unsupported language '{code}'. Supported: {', '.join(sorted(SUPPORTED_LANGUAGES))}"
            )

    translator = ArgosTranslator(auto_install=True)
    installed = translator.download_languages(
        target_langs,
        status_callback=lambda msg: console.print(f"[cyan]{msg}[/cyan]"),
    )

    tbl = Table(title="Installed Offline Argos Language Pairs")
    tbl.add_column("From")
    tbl.add_column("To")
    for src, tgt in installed:
        tbl.add_row(src.upper(), tgt.upper())
    console.print(tbl)


@app.command()
def inspect(
    text: str = typer.Argument(..., help="Sample English text to inspect."),
    chain: str = typer.Option(..., "--chain", help="Comma-separated language codes (1-5), e.g. fr,de,es"),
    backend: str = typer.Option("argos", "--backend", help="Backend: argos, nllb, google, google-cloud, deepl, mock"),
    deepl_key: Optional[str] = typer.Option(None, "--deepl-key", help="DeepL API key"),
    nllb_model_dir: Optional[str] = typer.Option(None, "--nllb-model-dir", help="Path to CTranslate2 NLLB-200 model"),
    dnt_file: Path = typer.Option(DEFAULT_DNT_PATH, "--dnt-file", help="Path to DNT glossary (.txt or .csv)"),
):
    """Dry-run Route Inspector, character volume estimator, and scientific entity preview."""
    chain_list = _parse_chain(chain)
    translator = build_translator(backend, deepl_key=deepl_key, nllb_model_dir=nllb_model_dir)
    masker = ScientificMasker(dnt_file=dnt_file if dnt_file.exists() else None)
    pipeline = SciChainPipeline(translator=translator, masker=masker)

    route_info = pipeline.inspect_route(chain_list, texts=[text])
    mask_res = masker.mask(text, use_html_tags=translator.supports_html_tags)

    console.print(Panel(f"[bold]{route_info['route']}[/bold]\nBackend: {route_info['backend']}", title="Route Inspector"))

    hop_table = Table(title="Hop Diagnostics")
    hop_table.add_column("Hop")
    hop_table.add_column("Mode")
    hop_table.add_column("Details")
    for idx, h in enumerate(route_info["hops"], start=1):
        hop_table.add_row(str(idx), h["mode"], h["note"])
    console.print(hop_table)

    vol = route_info.get("volume", {})
    if vol:
        console.print(
            f"[cyan]Volume estimate:[/cyan] {vol['source_chars']:,} source chars × "
            f"{vol['total_hops']} hops = [bold]{vol['estimated_total_chars']:,} total chars[/bold]"
        )

    ent_table = Table(title=f"Locked Scientific Entities ({len(mask_res.entities)})")
    ent_table.add_column("Placeholder")
    ent_table.add_column("Original Term")
    ent_table.add_column("Category")
    for e in mask_res.entities:
        ent_table.add_row(e.placeholder, e.original, e.category)
    console.print(ent_table)


@app.command()
def translate(
    text: str = typer.Argument(..., help="Input English text."),
    chain: str = typer.Option(..., "--chain", help="Comma-separated language codes (1-5), e.g. fr,de,es"),
    backend: str = typer.Option("argos", "--backend", help="Backend: argos, nllb, google, google-cloud, deepl, mock"),
    deepl_key: Optional[str] = typer.Option(None, "--deepl-key", help="DeepL API key (if --backend deepl)"),
    nllb_model_dir: Optional[str] = typer.Option(None, "--nllb-model-dir", help="Path to CTranslate2 NLLB-200 model"),
    dnt_file: Path = typer.Option(DEFAULT_DNT_PATH, "--dnt-file", help="Path to DNT glossary (.txt or .csv)"),
    show_hops: bool = typer.Option(False, "--show-hops", help="Print intermediate hop outputs"),
    qa_report: Optional[Path] = typer.Option(None, "--qa-report", help="Optional path to export QA JSON report"),
    docx_out: Optional[Path] = typer.Option(None, "--docx-out", help="Optional path to export a clean academic .docx"),
    author: str = typer.Option("", "--author", help="Author metadata for academic .docx (blank for anonymous)"),
    page_size: str = typer.Option("A4", "--page-size", help="Page size for .docx output: A4 or LETTER"),
):
    """Translate an English text string through 1-5 intermediate languages and back to English."""
    chain_list = _parse_chain(chain)
    translator = build_translator(backend, deepl_key=deepl_key, nllb_model_dir=nllb_model_dir)
    masker = ScientificMasker(dnt_file=dnt_file if dnt_file.exists() else None)
    pipeline = SciChainPipeline(translator=translator, masker=masker)

    res = pipeline.translate_segment(text, chain=chain_list, record_hops=show_hops)

    console.print(Panel(res.masked_input, title="Masked Input"))
    if show_hops:
        hop_table = Table(title="Intermediate Hops")
        hop_table.add_column("Hop")
        hop_table.add_column("Pair")
        hop_table.add_column("Status")
        hop_table.add_column("Output")
        for h in res.hops:
            status = "[green]OK[/green]" if h.validation.is_valid else "[red]FLAGGED[/red]"
            hop_table.add_row(str(h.hop_index), f"{h.source_lang}->{h.target_lang}", status, h.masked_output)
        console.print(hop_table)

    console.print(Panel(res.final_text, title="Final English Output", border_style="green"))

    if res.warnings:
        for w in res.warnings:
            console.print(f"[yellow]WARNING:[/yellow] {w}")

    if qa_report is not None:
        report_payload = {
            "source_text": res.source_text,
            "final_text": res.final_text,
            "flagged": res.flagged,
            "entity_count": len(res.entities),
            "warnings": res.warnings,
            "semantic_qa": res.semantic_qa.__dict__ if res.semantic_qa else None,
        }
        export_qa_report(report_payload, qa_report)
        console.print(f"[cyan]QA report written to:[/cyan] {qa_report}")

    if docx_out is not None:
        build_academic_docx(
            res.final_text,
            author=author,
            page_size=page_size,
            output_path=docx_out,
        )
        console.print(f"[cyan]Academic DOCX written to:[/cyan] {docx_out}")


@app.command()
def batch(
    input_file: Path = typer.Argument(..., help="Input file path (.txt, .docx, .pdf, .csv, .xlsx)"),
    output_file: Path = typer.Argument(..., help="Output file path (.txt, .docx, .csv, .xlsx)"),
    chain: str = typer.Option(..., "--chain", help="Comma-separated language codes (1-5), e.g. fr,de,es"),
    column: Optional[str] = typer.Option(None, "--column", help="Target column name (required for CSV/XLSX)"),
    backend: str = typer.Option("argos", "--backend", help="Backend: argos, nllb, google, google-cloud, deepl, mock"),
    deepl_key: Optional[str] = typer.Option(None, "--deepl-key", help="DeepL API key (if --backend deepl)"),
    nllb_model_dir: Optional[str] = typer.Option(None, "--nllb-model-dir", help="Path to CTranslate2 NLLB-200 model"),
    dnt_file: Path = typer.Option(DEFAULT_DNT_PATH, "--dnt-file", help="Path to DNT glossary (.txt or .csv)"),
    checkpoint: Optional[Path] = typer.Option(None, "--checkpoint", help="SQLite checkpoint path for crash recovery"),
    include_hops: bool = typer.Option(False, "--include-hops", help="Include hop-by-hop columns in CSV/XLSX output"),
    workers: Optional[int] = typer.Option(None, "--workers", help="Max concurrent workers for batch execution"),
    qa_report: Optional[Path] = typer.Option(None, "--qa-report", help="Optional path to export QA JSON report"),
    author: str = typer.Option("", "--author", help="Author metadata for .docx output (blank for anonymous)"),
    page_size: str = typer.Option("A4", "--page-size", help="Page size for academic .docx output: A4 or LETTER"),
):
    """Batch translate .txt, .docx, .pdf, .csv, or .xlsx files with SQLite checkpointing."""
    chain_list = _parse_chain(chain)
    translator = build_translator(backend, deepl_key=deepl_key, nllb_model_dir=nllb_model_dir)
    masker = ScientificMasker(dnt_file=dnt_file if dnt_file.exists() else None)
    pipeline = SciChainPipeline(translator=translator, masker=masker)

    ext = input_file.suffix.lower()
    if ext == ".txt":
        text = read_text_file(input_file)
        result = pipeline.translate_document(text, chain=chain_list, record_hops=False)
        if output_file.suffix.lower() == ".docx":
            build_academic_docx(
                result["final_text"],
                title=input_file.stem,
                author=author,
                page_size=page_size,
                output_path=output_file,
            )
        else:
            write_text_file(output_file, result["final_text"])
        qa_summary = result["qa_summary"]
    elif ext == ".docx":
        _, result = translate_docx_in_place(
            input_file,
            translate_texts_fn=lambda texts: pipeline.translate_batch(
                texts,
                chain=chain_list,
                checkpoint_db=checkpoint,
                max_workers=workers,
            ),
            output_path=output_file,
            title=input_file.stem,
            author=author,
        )
        qa_summary = result["qa_summary"]
    elif ext == ".pdf":
        pages = read_pdf_pages(input_file)
        result = pipeline.translate_batch(
            pages,
            chain=chain_list,
            checkpoint_db=checkpoint,
            max_workers=workers,
        )
        out_ext = output_file.suffix.lower()
        joined = "\n\n".join(p for p in result["outputs"] if p and p.strip())
        if out_ext == ".docx":
            build_academic_docx(
                joined,
                title=input_file.stem,
                author=author,
                page_size=page_size,
                output_path=output_file,
            )
        else:
            write_text_file(output_file, joined)
        qa_summary = result["qa_summary"]
    elif ext in {".csv", ".xlsx"}:
        if not column:
            raise typer.BadParameter("--column is required for CSV/XLSX files.")
        df = read_tabular(input_file)
        if column not in df.columns:
            raise typer.BadParameter(f"Column '{column}' not found. Available: {list(df.columns)}")
        rows = df[column].fillna("").astype(str).tolist()
        result = pipeline.translate_batch(
            rows,
            chain=chain_list,
            checkpoint_db=checkpoint,
            record_hops=include_hops,
            max_workers=workers,
        )
        if include_hops and "hop_columns" in result:
            for col_name, col_vals in result["hop_columns"].items():
                df[col_name] = col_vals
        df[f"{column}_scichain"] = result["outputs"]
        flagged_set = set(result["flagged_row_indices"])
        neg_set = set(result["negation_drift_row_indices"])
        df["scichain_flagged"] = [i in flagged_set for i in range(len(rows))]
        df["scichain_negation_drift"] = [i in neg_set for i in range(len(rows))]
        write_tabular(df, output_file)
        qa_summary = result["qa_summary"]
    else:
        raise typer.BadParameter(f"Unsupported input format: {ext}")

    console.print(json.dumps(qa_summary, indent=2))
    if qa_report is not None:
        export_qa_report(qa_summary, qa_report)
        console.print(f"[cyan]QA report written to:[/cyan] {qa_report}")


def main():
    app()


if __name__ == "__main__":
    main()
