"""Local sentence embedder shared by RAG, Mem0 and ours, with a content-hash cache so repeated texts are free."""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import numpy as np

from memory.llm import connect


class Embedder:
    def __init__(self, model_name: str, cache_path: Path = Path("cache/emb_cache.sqlite")):
        from sentence_transformers import SentenceTransformer  # slow import, keep it lazy

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_embedding_dimension()
        self.db = connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")
        self.lock = asyncio.Lock()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\0{text}".encode()).hexdigest()

    def _lookup(self, keys: list[str]) -> dict[str, np.ndarray]:
        found = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(chunk))})"
            found.update({k: np.frombuffer(v, dtype=np.float32) for k, v in self.db.execute(q, chunk)})
        return found

    async def encode(self, texts: list[str]) -> np.ndarray:
        """Unit-normalised float32 vectors, shape (len(texts), dim)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [self._key(t) for t in texts]
        found = self._lookup(keys)
        if len(found) < len(set(keys)):
            async with self.lock:  # one encode at a time; re-check so concurrent callers don't redo work
                found = self._lookup(keys)
                texts_by_key = dict(zip(keys, texts))
                missing = [k for k in texts_by_key if k not in found]
                if missing:
                    vecs = await asyncio.to_thread(self.model.encode, [texts_by_key[k] for k in missing],
                                                   batch_size=64, normalize_embeddings=True)
                    vecs = vecs.astype(np.float32)
                    with self.db:
                        self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                                            [(k, v.tobytes()) for k, v in zip(missing, vecs)])
                    found.update(zip(missing, vecs))
        return np.stack([found[k] for k in keys])
