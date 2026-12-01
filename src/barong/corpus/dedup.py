"""Dedup: hash tepat + MinHash-LSH (implementasi numpy sendiri, Broder 1997).

Shingle: 5-gram kata (teks berspasi) atau 10-gram karakter tanpa spasi (aksara, yang tidak
memakai spasi antarkata). Shingle per dokumen dibatasi 5000 hash terkecil (sketsa bottom-k,
konsisten antardokumen). 120 permutasi = 12 band × 10 baris → ambang lunak ≈ (1/12)^(1/10) ≈ 0,78;
pasangan kandidat diverifikasi dengan estimasi Jaccard ≥ JACCARD_MIN dari signature.
"""

from __future__ import annotations

import hashlib
import re
import zlib

import numpy as np

NUM_PERM, BANDS, ROWS = 120, 12, 10
JACCARD_MIN = 0.7
MAX_SHINGLES = 5000
_P = np.uint64(4294967311)
_rng = np.random.RandomState(20261123)
_A = _rng.randint(1, 2**32 - 1, NUM_PERM, dtype=np.int64).astype(np.uint64)
_B = _rng.randint(0, 2**32 - 1, NUM_PERM, dtype=np.int64).astype(np.uint64)
_WORDS = re.compile(r"\w+")
_WS = re.compile(r"\s+")


def exact_key(text: str) -> str:
    return hashlib.md5(_WS.sub(" ", text.lower()).strip().encode()).hexdigest()


def shingles(text: str, char_mode: bool) -> np.ndarray:
    if char_mode:
        s = _WS.sub("", text)
        grams = {s[i : i + 10] for i in range(max(1, len(s) - 9))}
    else:
        w = _WORDS.findall(text.lower())
        grams = {" ".join(w[i : i + 5]) for i in range(max(1, len(w) - 4))}
    h = np.fromiter((zlib.crc32(g.encode()) for g in grams), dtype=np.uint64, count=len(grams))
    h = np.unique(h)
    return h[:MAX_SHINGLES]


def signature(text: str, char_mode: bool) -> np.ndarray:
    h = shingles(text, char_mode)
    if h.size == 0:
        return np.full(NUM_PERM, 2**32 - 1, dtype=np.uint32)
    sig = ((_A[:, None] * h[None, :] + _B[:, None]) % _P).min(axis=1)
    return (sig & np.uint64(0xFFFFFFFF)).astype(np.uint32)


class UnionFind:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, x: int) -> int:
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_dup_clusters(sigs: np.ndarray) -> tuple[np.ndarray, int]:
    """sigs: [N, NUM_PERM] uint32. Mengembalikan root cluster per dokumen dan jumlah pasangan terverifikasi."""
    n = sigs.shape[0]
    uf = UnionFind(n)
    verified = 0
    bands = sigs.reshape(n, BANDS, ROWS)
    for b in range(BANDS):
        seen: dict[bytes, int] = {}
        for i in range(n):
            key = bands[i, b].tobytes()
            j = seen.get(key)
            if j is None:
                seen[key] = i
            elif uf.find(i) != uf.find(j) and float((sigs[i] == sigs[j]).mean()) >= JACCARD_MIN:
                uf.union(i, j)
                verified += 1
    roots = np.array([uf.find(i) for i in range(n)])
    return roots, verified
