"""Thread-safe SQLite checkpoint store with batched commits, chain keys, and hop persistence."""

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional


class CheckpointStore:
    """Persists completed segments and intermediate hops to SQLite for crash-safe resumption."""

    def __init__(self, db_path: Path, commit_every: int = 25):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.commit_every = max(1, commit_every)
        self._pending_writes = 0
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_tables()

    def _init_tables(self):
        with self._lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    row_id TEXT NOT NULL,
                    chain_key TEXT NOT NULL DEFAULT '',
                    source_text TEXT NOT NULL,
                    final_text TEXT NOT NULL,
                    flagged INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (row_id, chain_key)
                )
                """
            )
            # Migrate older databases that lacked chain_key column
            cols = {
                row[1]
                for row in self.conn.execute("PRAGMA table_info(checkpoints)").fetchall()
            }
            if "chain_key" not in cols:
                self.conn.execute(
                    "ALTER TABLE checkpoints ADD COLUMN chain_key TEXT NOT NULL DEFAULT ''"
                )

            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hop_checkpoints (
                    row_id TEXT NOT NULL,
                    chain_key TEXT NOT NULL,
                    hop_index INTEGER NOT NULL,
                    source_lang TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    masked_output TEXT NOT NULL,
                    is_valid INTEGER NOT NULL,
                    PRIMARY KEY (row_id, chain_key, hop_index)
                )
                """
            )
            self.conn.commit()

    def get(self, row_id: str, chain_key: str = "") -> Optional[Dict[str, Any]]:
        with self._lock:
            cur = self.conn.execute(
                """
                SELECT source_text, final_text, flagged, metadata_json
                FROM checkpoints
                WHERE row_id = ? AND chain_key = ?
                """,
                (str(row_id), chain_key),
            )
            row = cur.fetchone()
        if not row:
            return None
        return {
            "row_id": str(row_id),
            "chain_key": chain_key,
            "source_text": row[0],
            "final_text": row[1],
            "flagged": bool(row[2]),
            "metadata": json.loads(row[3]),
        }

    def save(
        self,
        row_id: str,
        source_text: str,
        final_text: str,
        flagged: bool,
        metadata: Dict[str, Any],
        chain_key: str = "",
        hops: Optional[List[Dict[str, Any]]] = None,
        force_commit: bool = False,
    ):
        with self._lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                    (row_id, chain_key, source_text, final_text, flagged, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(row_id),
                    chain_key,
                    source_text,
                    final_text,
                    int(flagged),
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )
            if hops:
                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO hop_checkpoints
                        (row_id, chain_key, hop_index, source_lang, target_lang, masked_output, is_valid)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            str(row_id),
                            chain_key,
                            int(h["hop_index"]),
                            str(h["source_lang"]),
                            str(h["target_lang"]),
                            str(h["masked_output"]),
                            int(bool(h["is_valid"])),
                        )
                        for h in hops
                    ],
                )
            self._pending_writes += 1
            if force_commit or self._pending_writes >= self.commit_every:
                self.conn.commit()
                self._pending_writes = 0

    def get_hops(self, row_id: str, chain_key: str = "") -> List[Dict[str, Any]]:
        with self._lock:
            cur = self.conn.execute(
                """
                SELECT hop_index, source_lang, target_lang, masked_output, is_valid
                FROM hop_checkpoints
                WHERE row_id = ? AND chain_key = ?
                ORDER BY hop_index ASC
                """,
                (str(row_id), chain_key),
            )
            rows = cur.fetchall()
        return [
            {
                "hop_index": r[0],
                "source_lang": r[1],
                "target_lang": r[2],
                "masked_output": r[3],
                "is_valid": bool(r[4]),
            }
            for r in rows
        ]

    def count_completed(self, chain_key: str = "") -> int:
        with self._lock:
            cur = self.conn.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE chain_key = ?",
                (chain_key,),
            )
            return int(cur.fetchone()[0])

    def flush(self):
        with self._lock:
            self.conn.commit()
            self._pending_writes = 0

    def close(self):
        with self._lock:
            self.conn.commit()
            self.conn.close()
