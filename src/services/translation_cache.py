"""线程安全的 SQLite 翻译缓存与 QPS 漏桶限流器（融合自参考代码01）。"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

from src.utils.logger import logger


class RateLimiter:
    """线程安全的漏桶 QPS 限流器，基于 monotonic 时钟。"""

    def __init__(self, max_qps: float = 4.0):
        self.max_qps = max(0.1, float(max_qps))
        self.min_interval = 1.0 / self.max_qps
        self._lock = threading.Lock()
        self._next_time = time.monotonic()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._next_time - now
            if delay > 0:
                time.sleep(delay)
            now = time.monotonic()
            self._next_time = max(self._next_time, now) + self.min_interval


class TranslationCache:
    """零外部 ORM 依赖的轻量级 SQLite 翻译缓存。"""

    def __init__(self, db_path: str = ".cache/translation_cache.db", enabled: bool = True):
        self.enabled = enabled
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        if self.enabled:
            self._init_db()

    def _init_db(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    source_text TEXT NOT NULL,
                    target_text TEXT NOT NULL,
                    model TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()
        except Exception as e:
            logger.warning("初始化翻译缓存数据库失败 (%s)，本次禁用缓存", e)
            self.enabled = False
            self._conn = None

    @staticmethod
    def _make_key(
        model: str,
        source_lang: str,
        target_lang: str,
        doc_type: str,
        source_text: str,
        context: str = "",
    ) -> str:
        raw = f"{model}|{source_lang}|{target_lang}|{doc_type}|{context}|{source_text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(
        self,
        model: str,
        source_lang: str,
        target_lang: str,
        doc_type: str,
        source_text: str,
        context: str = "",
    ) -> Optional[str]:
        if not self.enabled or self._conn is None:
            return None
        key = self._make_key(model, source_lang, target_lang, doc_type, source_text, context)
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT target_text FROM translations WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                return row[0] if row else None
            except Exception:
                return None

    def set(
        self,
        model: str,
        source_lang: str,
        target_lang: str,
        doc_type: str,
        source_text: str,
        target_text: str,
        context: str = "",
    ) -> None:
        if not self.enabled or self._conn is None or not target_text:
            return
        key = self._make_key(model, source_lang, target_lang, doc_type, source_text, context)
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO translations
                    (cache_key, source_text, target_text, model, target_lang, doc_type, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (key, source_text, target_text, model, target_lang, doc_type, time.time()),
                )
                self._conn.commit()
            except Exception:
                pass
