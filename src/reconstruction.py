"""Deterministic anchor-guided trace reconstruction with persistent worker pool."""
from __future__ import annotations

import atexit
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import Levenshtein

from pipeline_utils import reconstruct_sequence

_POOL = None
_POOL_SIZE = None


@lru_cache(maxsize=65536)
def split_anchor(read: str):
    """Locate CTCTGGAA within [84-24, 84+24] using exact fast path + Levenshtein <= 3 fallback."""
    anchor = "CTCTGGAA"
    position = 84
    window = 24
    edits = 3
    start_min = max(0, position - window)
    start_max = min(len(read), position + window)
    hits = []
    start = read.find(anchor, start_min)
    while 0 <= start <= start_max:
        hits.append(start)
        start = read.find(anchor, start + 1)
    if hits:
        start = min(hits, key=lambda x: (abs(x - position), x))
        return read[:start], read[start + 8 :], start, 0
    best = None
    chosen = None
    for start in range(start_min, start_max + 1):
        for length in range(5, 12):
            end = start + length
            if end > len(read):
                continue
            distance = Levenshtein.distance(read[start:end], anchor, score_cutoff=edits)
            if distance > edits:
                continue
            score = (distance, abs(start + length / 2 - (position + 4)), abs(length - 8), start)
            if best is None or score < best:
                best = score
                chosen = (start, end, distance)
    if chosen is None:
        return None
    start, end, distance = chosen
    return read[:start], read[end:], start, distance


def _one(job):
    reads, sides, length, anchored, algorithm = job
    if sides is None:
        return "A" * 168
    candidates = []
    algorithms = [0, 2] if algorithm == "ensemble" else [0 if algorithm == "dbma" else 2]
    for alg in algorithms:
        candidate = "".join(reconstruct_sequence(list(side), length, alg) for side in sides)
        if len(algorithms) == 1:
            return candidate
        full = candidate[:84] + "CTCTGGAA" + candidate[84:] if anchored else candidate
        candidates.append((sum(Levenshtein.distance(full, s) for s in reads), candidate))
    return min(enumerate(candidates), key=lambda x: (x[1][0], x[0]))[1][1]


def close_pool():
    global _POOL, _POOL_SIZE
    if _POOL is not None:
        _POOL.shutdown(wait=True, cancel_futures=True)
    _POOL = None
    _POOL_SIZE = None


atexit.register(close_pool)


def reconstruct(clusters, anchored: bool, algorithm: str, workers: int = 8):
    global _POOL, _POOL_SIZE
    jobs = []
    split_failures = 0
    for reads in clusters:
        if anchored:
            splits = [x for read in reads if (x := split_anchor(read)) is not None]
            if not splits:
                sides = None
                split_failures += 1
            else:
                sides = ([x[0] for x in splits], [x[1] for x in splits])
            length = 84
        else:
            sides = (reads,)
            length = 176
        jobs.append((reads, sides, length, anchored, algorithm))
    if workers == 1:
        return list(map(_one, jobs)), split_failures
    if _POOL is None or _POOL_SIZE != workers:
        close_pool()
        _POOL = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("fork")
        )
        _POOL_SIZE = workers
    return list(_POOL.map(_one, jobs, chunksize=4)), split_failures
