"""Core multi-hop back-translation pipeline (Mask -> Chain -> Validate -> Unmask)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from scichain.checkpoint import CheckpointStore
from scichain.chunker import DEFAULT_MAX_CHUNK_CHARS, chunk_document, reassemble_chunks
from scichain.engine.base import BaseTranslator
from scichain.languages import build_hop_pairs, estimate_character_volume, validate_language_chain
from scichain.masker import MaskedEntity, ScientificMasker
from scichain.validator import PlaceholderValidator, SemanticQAReport, ValidationReport


@dataclass
class HopTrace:
    hop_index: int
    source_lang: str
    target_lang: str
    masked_output: str
    validation: ValidationReport


@dataclass
class SegmentResult:
    source_text: str
    final_text: str
    masked_input: str
    entities: List[MaskedEntity]
    hops: List[HopTrace] = field(default_factory=list)
    flagged: bool = False
    warnings: List[str] = field(default_factory=list)
    semantic_qa: Optional[SemanticQAReport] = None


class SciChainPipeline:
    """Orchestrates 1-to-5 hop scientific back-translation with validation, concurrency, and checkpointing."""

    def __init__(
        self,
        translator: BaseTranslator,
        masker: Optional[ScientificMasker] = None,
        validator: Optional[PlaceholderValidator] = None,
        max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        retry_failed_hop: bool = True,
        enable_semantic_qa: bool = True,
        min_similarity: float = 0.35,
    ):
        self.translator = translator
        self.masker = masker or ScientificMasker()
        self.validator = validator or PlaceholderValidator()
        self.max_chunk_chars = max_chunk_chars
        self.retry_failed_hop = retry_failed_hop
        self.enable_semantic_qa = enable_semantic_qa
        self.min_similarity = min_similarity

    def _validate_hops(self, chain: List[str]):
        return build_hop_pairs(
            chain,
            backend_supported=self.translator.supported_languages,
            backend_name=self.translator.name,
        )

    def inspect_route(
        self,
        chain: List[str],
        texts: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Inspect direct vs. pivoted hops and estimate total character volume."""
        hop_pairs = self._validate_hops(chain)
        hop_details = self.translator.inspect_route_details(hop_pairs)
        validated = validate_language_chain(
            chain,
            backend_supported=self.translator.supported_languages,
            backend_name=self.translator.name,
        )
        info: Dict[str, Any] = {
            "backend": self.translator.name,
            "is_offline": self.translator.is_offline,
            "supports_html_tags": self.translator.supports_html_tags,
            "route": " -> ".join(["EN"] + [c.upper() for c in validated] + ["EN"]),
            "hop_count": len(hop_pairs),
            "has_pivoted_hops": any(h.mode == "pivoted" for h in hop_details),
            "hops": [
                {
                    "source_lang": h.source_lang,
                    "target_lang": h.target_lang,
                    "mode": h.mode,
                    "note": h.note,
                }
                for h in hop_details
            ],
        }
        if texts is not None:
            info["volume"] = estimate_character_volume(texts, validated)
        return info

    def translate_segment(
        self,
        text: str,
        chain: List[str],
        record_hops: bool = True,
        status_callback: Optional[Callable[[str], None]] = None,
        skip_prepare: bool = False,
    ) -> SegmentResult:
        hop_pairs = self._validate_hops(chain)
        if not skip_prepare:
            self.translator.prepare_chain(hop_pairs, status_callback=status_callback)

        use_html = bool(self.translator.supports_html_tags)
        mask_res = self.masker.mask(text, use_html_tags=use_html)

        current_text = mask_res.masked_text
        hop_traces: List[HopTrace] = []
        warnings: List[str] = []
        flagged = False

        for idx, (src_lang, tgt_lang) in enumerate(hop_pairs, start=1):
            if status_callback:
                status_callback(
                    f"Hop {idx}/{len(hop_pairs)} ({src_lang.upper()} → {tgt_lang.upper()})..."
                )
            payload = (
                self.masker.wrap_html_tokens(current_text) if use_html else current_text
            )
            translated = self.translator.translate(payload, src_lang, tgt_lang)
            val_report = self.validator.validate(translated, mask_res.mapping)

            if not val_report.is_valid and self.retry_failed_hop:
                retry_translated = self.translator.translate(payload, src_lang, tgt_lang)
                retry_report = self.validator.validate(retry_translated, mask_res.mapping)
                if retry_report.is_valid:
                    val_report = retry_report

            if not val_report.is_valid:
                flagged = True
                warnings.append(
                    f"Hop {idx} ({src_lang}->{tgt_lang}) parity issue: "
                    f"missing={val_report.missing_tokens}, "
                    f"extra={val_report.extra_tokens}, "
                    f"duplicates={val_report.duplicate_tokens}"
                )

            current_text = val_report.repaired_text
            if record_hops:
                hop_traces.append(
                    HopTrace(
                        hop_index=idx,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        masked_output=current_text,
                        validation=val_report,
                    )
                )

        final_text = self.masker.unmask(current_text, mask_res.mapping)
        sem_qa: Optional[SemanticQAReport] = None
        if self.enable_semantic_qa:
            sem_qa = self.validator.check_semantic_qa(
                text,
                final_text,
                min_similarity=self.min_similarity,
            )
            if sem_qa.negation_mismatch or sem_qa.low_similarity_flag:
                warnings.extend(sem_qa.notes)

        return SegmentResult(
            source_text=text,
            final_text=final_text,
            masked_input=mask_res.masked_text,
            entities=mask_res.entities,
            hops=hop_traces,
            flagged=flagged,
            warnings=warnings,
            semantic_qa=sem_qa,
        )

    def _translate_potentially_long_text(
        self,
        text: str,
        chain: List[str],
        record_hops: bool = False,
        status_callback: Optional[Callable[[str], None]] = None,
        skip_prepare: bool = False,
    ) -> SegmentResult:
        """Translate a single row/paragraph, chunking automatically if it exceeds max_chunk_chars."""
        if len(text) <= self.max_chunk_chars:
            return self.translate_segment(
                text,
                chain=chain,
                record_hops=record_hops,
                status_callback=status_callback,
                skip_prepare=skip_prepare,
            )

        chunks = chunk_document(text, max_chars=self.max_chunk_chars)
        seg_results = [
            self.translate_segment(
                c.text,
                chain=chain,
                record_hops=record_hops,
                status_callback=status_callback,
                skip_prepare=skip_prepare,
            )
            for c in chunks
        ]
        final_text = reassemble_chunks(chunks, [r.final_text for r in seg_results])
        all_entities = [e for r in seg_results for e in r.entities]
        all_warnings = [w for r in seg_results for w in r.warnings]
        flagged = any(r.flagged for r in seg_results)
        sem_qa = (
            self.validator.check_semantic_qa(text, final_text, min_similarity=self.min_similarity)
            if self.enable_semantic_qa
            else None
        )
        return SegmentResult(
            source_text=text,
            final_text=final_text,
            masked_input=" ".join(r.masked_input for r in seg_results),
            entities=all_entities,
            hops=seg_results[0].hops if (record_hops and len(seg_results) == 1) else [],
            flagged=flagged,
            warnings=all_warnings,
            semantic_qa=sem_qa,
        )

    def translate_document(
        self,
        text: str,
        chain: List[str],
        record_hops: bool = True,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        validated = validate_language_chain(
            chain,
            backend_supported=self.translator.supported_languages,
            backend_name=self.translator.name,
        )
        hop_pairs = self._validate_hops(validated)
        self.translator.prepare_chain(hop_pairs, status_callback=status_callback)

        chunks = chunk_document(text, max_chars=self.max_chunk_chars)
        results: List[SegmentResult] = []
        total_chunks = len(chunks)

        for idx, chunk in enumerate(chunks, start=1):
            def _chunk_status(msg: str, _idx: int = idx) -> None:
                if status_callback:
                    status_callback(f"Chunk {_idx}/{total_chunks} — {msg}")

            res = self.translate_segment(
                chunk.text,
                chain=validated,
                record_hops=record_hops,
                status_callback=_chunk_status if status_callback else None,
                skip_prepare=True,
            )
            results.append(res)
            if progress_callback:
                progress_callback(idx, total_chunks)

        final_text = reassemble_chunks(chunks, [r.final_text for r in results])
        total_entities = sum(len(r.entities) for r in results)
        flagged_count = sum(1 for r in results if r.flagged)
        neg_drifts = sum(
            1 for r in results if r.semantic_qa and r.semantic_qa.negation_mismatch
        )
        low_sim_count = sum(
            1 for r in results if r.semantic_qa and r.semantic_qa.low_similarity_flag
        )
        avg_sim = (
            round(
                sum(r.semantic_qa.similarity_score for r in results if r.semantic_qa) / len(results),
                4,
            )
            if results and all(r.semantic_qa is not None for r in results)
            else 1.0
        )
        pass_rate = ((len(results) - flagged_count) / len(results) * 100.0) if results else 100.0

        return {
            "final_text": final_text,
            "segments": results,
            "qa_summary": {
                "total_chunks": len(results),
                "total_masked_entities": total_entities,
                "flagged_chunks": flagged_count,
                "parity_pass_rate_pct": round(pass_rate, 2),
                "negation_drift_chunks": neg_drifts,
                "low_similarity_chunks": low_sim_count,
                "avg_similarity_score": avg_sim,
                "backend": self.translator.name,
                "route": " -> ".join(["EN"] + [c.upper() for c in validated] + ["EN"]),
            },
        }

    def _translate_native_minibatch(
        self,
        indices: List[int],
        rows: List[str],
        hop_pairs: List[tuple],
        record_hops: bool,
        status_callback: Optional[Callable[[str], None]],
        completed_so_far: int,
        total_rows: int,
    ) -> List[SegmentResult]:
        """Translate a mini-batch of short rows in lockstep across hops using translator.translate_batch."""
        use_html = bool(self.translator.supports_html_tags)
        source_texts = [str(rows[i]) for i in indices]
        mask_results = [self.masker.mask(txt, use_html_tags=use_html) for txt in source_texts]

        current_texts = [mr.masked_text for mr in mask_results]
        hop_traces_per_row: List[List[HopTrace]] = [[] for _ in indices]
        warnings_per_row: List[List[str]] = [[] for _ in indices]
        flagged_per_row: List[bool] = [False for _ in indices]

        batch_start_num = completed_so_far + 1
        batch_end_num = min(completed_so_far + len(indices), total_rows)

        for hop_idx, (src_lang, tgt_lang) in enumerate(hop_pairs, start=1):
            if status_callback:
                status_callback(
                    f"Rows {batch_start_num}–{batch_end_num}/{total_rows} — "
                    f"Hop {hop_idx}/{len(hop_pairs)} ({src_lang.upper()} → {tgt_lang.upper()})..."
                )
            payloads = [
                self.masker.wrap_html_tokens(t) if use_html else t for t in current_texts
            ]
            translated_list = self.translator.translate_batch(payloads, src_lang, tgt_lang)

            for j in range(len(indices)):
                val_report = self.validator.validate(
                    translated_list[j], mask_results[j].mapping
                )
                if not val_report.is_valid and self.retry_failed_hop:
                    retry_translated = self.translator.translate(
                        payloads[j], src_lang, tgt_lang
                    )
                    retry_report = self.validator.validate(
                        retry_translated, mask_results[j].mapping
                    )
                    if retry_report.is_valid:
                        val_report = retry_report

                if not val_report.is_valid:
                    flagged_per_row[j] = True
                    warnings_per_row[j].append(
                        f"Hop {hop_idx} ({src_lang}->{tgt_lang}) parity issue: "
                        f"missing={val_report.missing_tokens}, "
                        f"extra={val_report.extra_tokens}, "
                        f"duplicates={val_report.duplicate_tokens}"
                    )

                current_texts[j] = val_report.repaired_text
                if record_hops:
                    hop_traces_per_row[j].append(
                        HopTrace(
                            hop_index=hop_idx,
                            source_lang=src_lang,
                            target_lang=tgt_lang,
                            masked_output=current_texts[j],
                            validation=val_report,
                        )
                    )

        segment_results: List[SegmentResult] = []
        for j, src_text in enumerate(source_texts):
            final_text = self.masker.unmask(current_texts[j], mask_results[j].mapping)
            sem_qa: Optional[SemanticQAReport] = None
            if self.enable_semantic_qa:
                sem_qa = self.validator.check_semantic_qa(
                    src_text,
                    final_text,
                    min_similarity=self.min_similarity,
                )
                if sem_qa.negation_mismatch or sem_qa.low_similarity_flag:
                    warnings_per_row[j].extend(sem_qa.notes)

            segment_results.append(
                SegmentResult(
                    source_text=src_text,
                    final_text=final_text,
                    masked_input=mask_results[j].masked_text,
                    entities=mask_results[j].entities,
                    hops=hop_traces_per_row[j],
                    flagged=flagged_per_row[j],
                    warnings=warnings_per_row[j],
                    semantic_qa=sem_qa,
                )
            )
        return segment_results

    def translate_batch(
        self,
        rows: List[str],
        chain: List[str],
        checkpoint_db: Optional[Path] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        record_hops: bool = False,
        max_workers: Optional[int] = None,
        commit_every: int = 25,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        validated = validate_language_chain(
            chain,
            backend_supported=self.translator.supported_languages,
            backend_name=self.translator.name,
        )
        hop_pairs = self._validate_hops(validated)
        chain_key = ">".join(validated)
        workers = max(1, max_workers if max_workers is not None else self.translator.max_concurrency)

        self.translator.prepare_chain(hop_pairs, status_callback=status_callback)

        store = CheckpointStore(checkpoint_db, commit_every=commit_every) if checkpoint_db else None
        total = len(rows)
        outputs: List[str] = [""] * total
        flagged_set = set()
        negation_drift_rows: List[int] = []
        low_similarity_rows: List[int] = []
        similarity_scores: List[float] = []
        total_entities = 0
        resumed_count = 0

        hop_col_names = [
            f"hop_{i}_{src}_to_{tgt}" for i, (src, tgt) in enumerate(hop_pairs, start=1)
        ]
        hop_columns: Dict[str, List[str]] = (
            {col: [""] * total for col in hop_col_names} if record_hops else {}
        )

        pending_indices: List[int] = []
        completed = 0

        try:
            # First pass: resolve empty rows & checkpoint hits
            for idx, raw_row in enumerate(rows):
                row_text = str(raw_row)
                row_id = str(idx)
                cached = store.get(row_id, chain_key=chain_key) if store else None

                if cached and cached["source_text"] == row_text:
                    outputs[idx] = cached["final_text"]
                    resumed_count += 1
                    if cached["flagged"]:
                        flagged_set.add(idx)
                    meta = cached["metadata"]
                    total_entities += int(meta.get("entity_count", 0))
                    if meta.get("negation_mismatch"):
                        negation_drift_rows.append(idx)
                    if meta.get("low_similarity"):
                        low_similarity_rows.append(idx)
                    if "similarity_score" in meta:
                        similarity_scores.append(float(meta["similarity_score"]))
                    if record_hops and store:
                        saved_hops = store.get_hops(row_id, chain_key=chain_key)
                        for h in saved_hops:
                            h_idx = h["hop_index"] - 1
                            if 0 <= h_idx < len(hop_col_names):
                                hop_columns[hop_col_names[h_idx]][idx] = h["masked_output"]
                    completed += 1
                    if progress_callback:
                        progress_callback(completed, total)
                elif not row_text.strip():
                    outputs[idx] = ""
                    completed += 1
                    if progress_callback:
                        progress_callback(completed, total)
                else:
                    pending_indices.append(idx)

            def _process_one(idx: int, item_status_cb: Optional[Callable[[str], None]] = None):
                row_text = str(rows[idx])
                res = self._translate_potentially_long_text(
                    row_text,
                    chain=validated,
                    record_hops=record_hops,
                    status_callback=item_status_cb,
                    skip_prepare=True,
                )
                return idx, row_text, res

            def _record_result(idx: int, row_text: str, res: SegmentResult):
                nonlocal total_entities, completed
                outputs[idx] = res.final_text
                if res.flagged:
                    flagged_set.add(idx)
                total_entities += len(res.entities)

                neg_flag = bool(res.semantic_qa and res.semantic_qa.negation_mismatch)
                low_sim = bool(res.semantic_qa and res.semantic_qa.low_similarity_flag)
                sim_score = res.semantic_qa.similarity_score if res.semantic_qa else 1.0
                if neg_flag:
                    negation_drift_rows.append(idx)
                if low_sim:
                    low_similarity_rows.append(idx)
                similarity_scores.append(sim_score)

                hop_records = None
                if record_hops and res.hops:
                    hop_records = []
                    for h in res.hops:
                        col_idx = h.hop_index - 1
                        if 0 <= col_idx < len(hop_col_names):
                            hop_columns[hop_col_names[col_idx]][idx] = h.masked_output
                        hop_records.append(
                            {
                                "hop_index": h.hop_index,
                                "source_lang": h.source_lang,
                                "target_lang": h.target_lang,
                                "masked_output": h.masked_output,
                                "is_valid": h.validation.is_valid,
                            }
                        )

                if store:
                    store.save(
                        row_id=str(idx),
                        source_text=row_text,
                        final_text=res.final_text,
                        flagged=res.flagged,
                        metadata={
                            "entity_count": len(res.entities),
                            "warnings": res.warnings,
                            "negation_mismatch": neg_flag,
                            "low_similarity": low_sim,
                            "similarity_score": sim_score,
                            "backend": self.translator.name,
                        },
                        chain_key=chain_key,
                        hops=hop_records,
                    )

                completed += 1
                if progress_callback:
                    progress_callback(completed, total)

            if self.translator.uses_native_batch and pending_indices:
                short_indices = [
                    i for i in pending_indices if len(str(rows[i])) <= self.max_chunk_chars
                ]
                long_indices = [
                    i for i in pending_indices if len(str(rows[i])) > self.max_chunk_chars
                ]

                for start in range(0, len(short_indices), 25):
                    mb = short_indices[start : start + 25]
                    seg_results = self._translate_native_minibatch(
                        mb,
                        rows=rows,
                        hop_pairs=hop_pairs,
                        record_hops=record_hops,
                        status_callback=status_callback,
                        completed_so_far=completed,
                        total_rows=total,
                    )
                    for idx_item, seg_res in zip(mb, seg_results):
                        _record_result(idx_item, str(rows[idx_item]), seg_res)

                for idx_item in long_indices:
                    def _long_cb(msg: str, _c: int = completed + 1) -> None:
                        if status_callback:
                            status_callback(f"Item {_c}/{total} — {msg}")

                    idx_out, row_text, res = _process_one(
                        idx_item, item_status_cb=_long_cb if status_callback else None
                    )
                    _record_result(idx_out, row_text, res)
            elif workers > 1 and len(pending_indices) > 1:
                if status_callback:
                    status_callback(
                        f"Translating {len(pending_indices)} items across {workers} workers..."
                    )
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(_process_one, idx) for idx in pending_indices]
                    for fut in as_completed(futures):
                        idx, row_text, res = fut.result()
                        _record_result(idx, row_text, res)
            else:
                for idx in pending_indices:
                    def _item_cb(msg: str, _c: int = completed + 1) -> None:
                        if status_callback:
                            status_callback(f"Item {_c}/{total} — {msg}")

                    idx_out, row_text, res = _process_one(
                        idx, item_status_cb=_item_cb if status_callback else None
                    )
                    _record_result(idx_out, row_text, res)

            if store:
                store.flush()
        finally:
            if store:
                store.close()

        flagged_rows = sorted(flagged_set)
        pass_rate = ((total - len(flagged_rows)) / total * 100.0) if total else 100.0
        avg_sim = (
            round(sum(similarity_scores) / len(similarity_scores), 4)
            if similarity_scores
            else 1.0
        )

        result_dict: Dict[str, Any] = {
            "outputs": outputs,
            "flagged_row_indices": flagged_rows,
            "negation_drift_row_indices": sorted(negation_drift_rows),
            "low_similarity_row_indices": sorted(low_similarity_rows),
            "qa_summary": {
                "total_rows": total,
                "resumed_from_checkpoint": resumed_count,
                "total_masked_entities": total_entities,
                "flagged_rows": len(flagged_rows),
                "parity_pass_rate_pct": round(pass_rate, 2),
                "negation_drift_rows": len(negation_drift_rows),
                "low_similarity_rows": len(low_similarity_rows),
                "avg_similarity_score": avg_sim,
                "backend": self.translator.name,
                "route": " -> ".join(["EN"] + [c.upper() for c in validated] + ["EN"]),
            },
        }
        if record_hops:
            result_dict["hop_columns"] = hop_columns
        return result_dict
