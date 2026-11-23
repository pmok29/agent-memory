"""Local sentence embedder shared by RAG, Mem0 and ours, with a content-hash cache so repeated texts are free."""
from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from pathlib import Path

import numpy as np


class Embedder:
    def __init__(self, model_name: str, cache_path: Path = Path("cache/emb_cache.sqlite")):
        from sentence_transformers import SentenceTransformer  # slow import, keep it lazy

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_embedding_dimension()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")
        self.lock = asyncio.Lock()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\0{text}".encode()).hexdigest()

    async def encode(self, texts: list[str]) -> np.ndarray:
        """Unit-normalised float32 vectors, shape (len(texts), dim)."""
        keys = [self._key(t) for t in texts]
        found = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(chunk))})"
            found.update({k: np.frombuffer(v, dtype=np.float32) for k, v in self.db.execute(q, chunk)})
        missing = list(dict.fromkeys(k for k in keys if k not in found))
        if missing:
            texts_by_key = dict(zip(keys, texts))
            async with self.lock:  # one encode at a time; the model is not re-entrant-friendly
                vecs = await asyncio.to_thread(
                    self.model.encode, [texts_by_key[k] for k in missing], batch_size=64, normalize_embeddings=True
                )
            vecs = vecs.astype(np.float32)
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", [(k, v.tobytes()) for k, v in zip(missing, vecs)])
            found.update(zip(missing, vecs))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([found[k] for k in keys])
