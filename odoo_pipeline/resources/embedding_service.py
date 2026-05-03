"""
Embedding Service Resource
==========================
Batch code embedding computation for semantic deduplication (Phase 4).
Supports microsoft/unixcoder-base, all-MiniLM-L6-v2, or hash fallback.
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Code embedding service with tiered model fallback and LRU caching."""

    def __init__(self, model_name="microsoft/unixcoder-base", device="auto",
                 batch_size=128, max_seq_length=512, cache_size=50000, normalize=True):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.cache_size = cache_size
        self.normalize = normalize
        self._model = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._embedding_dim: Optional[int] = None
        self._is_initialized = False
        self._fallback_mode = False
        self._stats = {"total_embedded": 0, "cache_hits": 0, "cache_misses": 0, "batches": 0}

    def _initialize(self):
        if self._is_initialized:
            return
        try:
            from sentence_transformers import SentenceTransformer
            if self.device == "auto":
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.device
            self._model = SentenceTransformer(self.model_name, device=device)
            self._embedding_dim = self._model.get_sentence_embedding_dimension()
            self._is_initialized = True
            logger.info(f"EmbeddingService: {self.model_name} on {device}, dim={self._embedding_dim}")
            return
        except Exception as e:
            logger.warning(f"sentence-transformers failed: {e}")

        # Hash-based fallback
        logger.warning("Using hash-based embedding fallback")
        self._embedding_dim = 256
        self._is_initialized = True
        self._fallback_mode = True

    def _cache_key(self, text: str) -> str:
        return hashlib.md5(text[:1000].encode("utf-8")).hexdigest()

    def embed_single(self, text: str) -> np.ndarray:
        self._initialize()
        key = self._cache_key(text)
        if key in self._cache:
            self._cache.move_to_end(key)
            self._stats["cache_hits"] += 1
            return self._cache[key]
        self._stats["cache_misses"] += 1
        text = text[:self.max_seq_length * 4]
        if self._model and not self._fallback_mode:
            emb = self._model.encode(text, normalize_embeddings=self.normalize, show_progress_bar=False)
        else:
            emb = self._embed_hash(text)
        emb = np.asarray(emb, dtype=np.float32)
        self._cache[key] = emb
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        self._stats["total_embedded"] += 1
        return emb

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        self._initialize()
        results = np.zeros((len(texts), self._embedding_dim), dtype=np.float32)
        uncached_idx, uncached_texts = [], []
        for i, t in enumerate(texts):
            key = self._cache_key(t)
            if key in self._cache:
                self._cache.move_to_end(key)
                results[i] = self._cache[key]
                self._stats["cache_hits"] += 1
            else:
                uncached_idx.append(i)
                uncached_texts.append(t[:self.max_seq_length * 4])
                self._stats["cache_misses"] += 1
        if uncached_texts:
            if self._model and not self._fallback_mode:
                embs = self._model.encode(uncached_texts, batch_size=self.batch_size,
                                          normalize_embeddings=self.normalize, show_progress_bar=False)
            else:
                embs = np.array([self._embed_hash(t) for t in uncached_texts])
            for idx, emb_idx in enumerate(uncached_idx):
                e = np.asarray(embs[idx], dtype=np.float32)
                results[emb_idx] = e
                key = self._cache_key(texts[emb_idx])
                self._cache[key] = e
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            self._stats["total_embedded"] += len(uncached_texts)
            self._stats["batches"] += 1
        return results

    def _embed_hash(self, text: str) -> np.ndarray:
        tokens = text.lower().split()
        vec = np.zeros(self._embedding_dim, dtype=np.float32)
        for token in tokens:
            vec[hash(token) % self._embedding_dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def cosine_similarity_matrix(self, embeddings: np.ndarray, query: np.ndarray) -> np.ndarray:
        return np.dot(embeddings, query) if self.normalize else (
            np.dot(embeddings, query) / np.maximum(
                np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query), 1e-8))

    @property
    def embedding_dim(self) -> int:
        self._initialize()
        return self._embedding_dim

    def get_stats(self) -> Dict:
        return {**self._stats, "cache_size": len(self._cache), "model": self.model_name,
                "fallback": self._fallback_mode}
