"""
Deduplication Asset (Phase 4)
==============================
Multi-stage deduplication: MinHash LSH (Stage 1) + SemDeDup (Stage 2).
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from odoo_pipeline.resources.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class MinHashDeduplicator:
    """
    Stage 1: MinHash LSH with banding for O(1) candidate generation.
    Uses datasketch library when available, falls back to custom implementation.
    """

    def __init__(self, num_perms=256, shingle_size=7, threshold=0.70, num_bands=32):
        self.num_perms = num_perms
        self.shingle_size = shingle_size
        self.threshold = threshold
        self.num_bands = num_bands
        self._use_datasketch = False
        self._lsh = None
        self._store = {}
        self._counter = 0
        self._stats = {"candidates": 0, "confirmed": 0, "false_positives": 0, "stored": 0}

        self._initialize()

    def _initialize(self):
        try:
            from datasketch import MinHash, MinHashLSH
            self._lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perms)
            self._use_datasketch = True
            logger.info(f"MinHash: datasketch LSH (perms={self.num_perms}, threshold={self.threshold})")
        except ImportError:
            logger.info("MinHash: using built-in implementation (install datasketch for production)")
            self._use_datasketch = False
            self._band_buckets = [defaultdict(list) for _ in range(self.num_bands)]
            self._stored_shingles = {}
            self._rows_per_band = self.num_perms // self.num_bands
            primes = []
            c = 10007
            while len(primes) < self.num_perms * 2:
                if all(c % p != 0 for p in range(2, int(c**0.5) + 1)):
                    primes.append(c)
                c += 2
            self._hash_params = [(primes[i], primes[i + self.num_perms]) for i in range(self.num_perms)]

    def _shingle(self, text: str) -> Set[int]:
        tokens = re.sub(r'\s+', ' ', text.lower()).split()
        shingles = set()
        for i in range(len(tokens) - self.shingle_size + 1):
            s = ' '.join(tokens[i:i + self.shingle_size])
            shingles.add(hash(s) & 0xFFFFFFFF)
        return shingles if shingles else {hash(text) & 0xFFFFFFFF}

    def is_near_duplicate(self, text: str, doc_id: Optional[str] = None) -> bool:
        if not text or len(text) < 20:
            return False

        if self._use_datasketch:
            return self._check_datasketch(text, doc_id)
        return self._check_builtin(text)

    def _check_datasketch(self, text: str, doc_id: Optional[str] = None) -> bool:
        from datasketch import MinHash

        m = MinHash(num_perm=self.num_perms)
        for s in self._shingle(text):
            m.update(str(s).encode('utf-8'))

        # Query for near duplicates
        results = self._lsh.query(m)
        if results:
            self._stats["confirmed"] += 1
            return True

        # Insert
        key = doc_id or f"doc_{self._counter}"
        self._counter += 1
        try:
            self._lsh.insert(key, m)
            self._stats["stored"] += 1
        except ValueError:
            pass  # Key already exists
        return False

    def _check_builtin(self, text: str) -> bool:
        shingles = self._shingle(text)
        sig = self._compute_minhash(shingles)
        band_hashes = []
        for b in range(self.num_bands):
            start = b * self._rows_per_band
            end = start + self._rows_per_band
            band_hashes.append(hash(sig[start:end]))

        # LSH candidate lookup
        candidates = set()
        for bi, bh in enumerate(band_hashes):
            if bh in self._band_buckets[bi]:
                candidates.update(self._band_buckets[bi][bh])

        # Exact Jaccard confirmation
        if candidates:
            self._stats["candidates"] += len(candidates)
            for cand_idx in candidates:
                if cand_idx in self._stored_shingles:
                    a, b = shingles, self._stored_shingles[cand_idx]
                    jaccard = len(a & b) / len(a | b) if (a | b) else 0.0
                    if jaccard >= self.threshold:
                        self._stats["confirmed"] += 1
                        return True
                    self._stats["false_positives"] += 1

        # Store
        if self._counter < 80000:
            idx = self._counter
            self._counter += 1
            self._stored_shingles[idx] = shingles
            for bi, bh in enumerate(band_hashes):
                self._band_buckets[bi][bh].append(idx)
            self._stats["stored"] += 1
        return False

    def _compute_minhash(self, shingles: Set[int]) -> tuple:
        sig = []
        for a, b in self._hash_params:
            min_val = float('inf')
            for s in shingles:
                h = (a * s + b) % ((1 << 31) - 1)
                if h < min_val:
                    min_val = h
            sig.append(min_val)
        return tuple(sig)

    def get_stats(self) -> Dict:
        return self._stats


class SemDeDup:
    """
    Stage 2: Semantic deduplication using pre-trained code embeddings.
    Groups entries by K-means clusters, then removes high-similarity pairs.
    """

    def __init__(self, embedding_service: EmbeddingService, similarity_threshold=0.92,
                 num_clusters=50, max_entries=100000):
        self.embedding_service = embedding_service
        self.similarity_threshold = similarity_threshold
        self.num_clusters = num_clusters
        self.max_entries = max_entries
        self._embeddings: List[np.ndarray] = []
        self._entry_indices: List[int] = []
        self._stats = {"total_checked": 0, "duplicates_found": 0}

    def check_duplicate(self, text: str) -> bool:
        """Online check: is this text a semantic duplicate of something already seen?"""
        if not text or len(text) < 30:
            return False

        emb = self.embedding_service.embed_single(text)
        self._stats["total_checked"] += 1

        # Compare against recent embeddings (sliding window for efficiency)
        if self._embeddings:
            window = self._embeddings[-3000:]  # Compare against last 3000
            matrix = np.stack(window)
            sims = self.embedding_service.cosine_similarity_matrix(matrix, emb)
            if np.max(sims) >= self.similarity_threshold:
                self._stats["duplicates_found"] += 1
                return True

        if len(self._embeddings) < self.max_entries:
            self._embeddings.append(emb)
        return False

    def deduplicate_batch(self, entries: List[Dict], quality_key="quality_score") -> List[Dict]:
        """
        Batch deduplication with K-means clustering.
        Keeps highest-quality entry from each duplicate group.
        """
        if len(entries) < 2:
            return entries

        # Compute embeddings
        texts = [e.get("instruction", "") + " " + e.get("output", "")[:300] for e in entries]
        embeddings = self.embedding_service.embed_batch(texts)

        # K-means clustering
        try:
            from sklearn.cluster import MiniBatchKMeans
            k = min(self.num_clusters, len(entries) // 2, len(entries))
            if k < 2:
                return entries
            kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=256)
            labels = kmeans.fit_predict(embeddings)
        except ImportError:
            logger.warning("scikit-learn not available, skipping batch SemDeDup")
            return entries

        # Within each cluster, remove high-similarity pairs
        keep_indices = set(range(len(entries)))
        clusters = defaultdict(list)
        for i, label in enumerate(labels):
            clusters[label].append(i)

        for cluster_indices in clusters.values():
            if len(cluster_indices) < 2:
                continue

            cluster_embs = embeddings[cluster_indices]
            # Pairwise similarity within cluster
            for i in range(len(cluster_indices)):
                if cluster_indices[i] not in keep_indices:
                    continue
                for j in range(i + 1, len(cluster_indices)):
                    if cluster_indices[j] not in keep_indices:
                        continue
                    sim = float(np.dot(cluster_embs[i], cluster_embs[j]))
                    if sim >= self.similarity_threshold:
                        # Keep the one with higher quality
                        qi = entries[cluster_indices[i]].get("metadata", {}).get(quality_key, 0)
                        qj = entries[cluster_indices[j]].get("metadata", {}).get(quality_key, 0)
                        remove_idx = cluster_indices[j] if qi >= qj else cluster_indices[i]
                        keep_indices.discard(remove_idx)
                        self._stats["duplicates_found"] += 1

        return [entries[i] for i in sorted(keep_indices)]

    def get_stats(self) -> Dict:
        return self._stats


class CrossVersionDeduplicator:
    """Cross-version dedup: detects backported fixes across Odoo versions."""

    def __init__(self):
        self._seen: Set[str] = set()
        self._stats = {"checked": 0, "duplicates": 0}

    def is_cross_version_duplicate(self, diff: str) -> bool:
        if not diff:
            return False
        normalized = diff
        normalized = re.sub(r'@@ -\d+,?\d* \+\d+,?\d* @@', '@@', normalized)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        normalized = re.sub(r'\b\d{2}\.0\b', 'VER', normalized)
        h = hashlib.md5(normalized.encode()).hexdigest()[:20]
        self._stats["checked"] += 1
        if h in self._seen:
            self._stats["duplicates"] += 1
            return True
        self._seen.add(h)
        return False

    def get_stats(self) -> Dict:
        return self._stats


class DeduplicationPipeline:
    """Orchestrates all deduplication stages."""

    def __init__(self, config: Dict[str, Any]):
        dedup_cfg = config.get("deduplication", {})
        mh_cfg = dedup_cfg.get("minhash", {})
        sd_cfg = dedup_cfg.get("semdedup", {})

        # Stage 1: MinHash
        self.minhash_enabled = mh_cfg.get("enabled", True)
        self.minhash = MinHashDeduplicator(
            num_perms=mh_cfg.get("num_permutations", 256),
            shingle_size=mh_cfg.get("shingle_size", 7),
            threshold=mh_cfg.get("jaccard_threshold", 0.70),
        ) if self.minhash_enabled else None

        # Stage 2: SemDeDup
        self.semdedup_enabled = sd_cfg.get("enabled", True)
        self.embedding_service = EmbeddingService(
            model_name=sd_cfg.get("model", "microsoft/unixcoder-base"),
            device=sd_cfg.get("device", "auto"),
            batch_size=sd_cfg.get("batch_size", 128),
        ) if self.semdedup_enabled else None
        self.semdedup = SemDeDup(
            embedding_service=self.embedding_service,
            similarity_threshold=sd_cfg.get("similarity_threshold", 0.92),
            num_clusters=sd_cfg.get("num_clusters", 50),
        ) if self.semdedup_enabled and self.embedding_service else None

        # Cross-version
        self.xver_enabled = dedup_cfg.get("cross_version", {}).get("enabled", True)
        self.xver_dedup = CrossVersionDeduplicator() if self.xver_enabled else None

    def is_duplicate(self, entry: Dict[str, Any]) -> bool:
        """Check if entry is a duplicate at any stage. Returns True if duplicate."""
        text = entry.get("output", "")
        diff = entry.get("output", "")  # Output contains the diff/code

        # Stage 1: MinHash
        if self.minhash and self.minhash.is_near_duplicate(text):
            return True

        # Stage 2: SemDeDup (online mode)
        if self.semdedup:
            check_text = entry.get("instruction", "") + " " + text[:300]
            if self.semdedup.check_duplicate(check_text):
                return True

        # Cross-version
        if self.xver_dedup and self.xver_dedup.is_cross_version_duplicate(diff):
            return True

        return False

    def get_report(self) -> Dict:
        report = {}
        if self.minhash:
            report["minhash"] = self.minhash.get_stats()
        if self.semdedup:
            report["semdedup"] = self.semdedup.get_stats()
        if self.xver_dedup:
            report["cross_version"] = self.xver_dedup.get_stats()
        return report
