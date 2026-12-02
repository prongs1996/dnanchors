#!/usr/bin/env python3
"""Fixed long-block systematic IRA LDPC codec for equal-budget DNAnchors experiments.

Fixes all three defects of the legacy DNAnchors LDPC codec:
1. Algebraic consistency: H = [H1 | H2] with bi-diagonal H2 guarantees full rank M,
   systematic [u | p] encoding, and exact (H @ c) % 2 == 0 with zero column-order bug.
2. Column/graph quality: Balanced regular column-weight-4 H1 with distinct nonzero
   columns (zero duplicate columns; removes the d_min=2 defect of seed-2 matrices).
3. Block length: Encodes the full 8,815-byte (70,520-bit) payload as a single
   long-block LDPC codeword interleaved across all 255 strands, preserving the exact
   synthesis budget (255 x 176 payload bp) and code rates:
   - Without anchors: N = 87,720, K = 70,520, M = 17,200 (R = 205/255 = 0.8039)
   - With anchors:    N = 83,640, K = 70,520, M = 13,120 (R = 215/255 = 0.8431)
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np
from scipy import sparse
from ldpc import BpDecoder

BASES = "ACGT"
INDEXES = ["".join(BASES[(i >> shift) & 3] for shift in (6, 4, 2, 0)) for i in range(255)]
ANCHOR = "CTCTGGAA"
ANCHOR_POS = 84
PAYLOAD_BYTES = 8815
PAYLOAD_BITS = PAYLOAD_BYTES * 8  # 70,520


@dataclass(frozen=True)
class IraLdpcCode:
    anchored: bool
    seed: int
    col_weight: int
    n: int
    k: int
    m: int
    bits_per_strand: int
    H: sparse.csr_matrix
    H1: sparse.csr_matrix
    perm: np.ndarray
    inv_perm: np.ndarray
    whitening_mask: np.ndarray
    h_sha256: str


@lru_cache(maxsize=32)
def build_code(anchored: bool, seed: int = 42, col_weight: int = 4) -> IraLdpcCode:
    """Construct a deterministic full-rank systematic IRA LDPC code for either arm."""
    bits_per_strand = 328 if anchored else 344
    n = 255 * bits_per_strand  # 83,640 (anchored) or 87,720 (unanchored)
    k = PAYLOAD_BITS  # 70,520
    m = n - k  # 13,120 (anchored) or 17,200 (unanchored)

    rng = np.random.default_rng(seed)
    total_edges = k * col_weight
    # Balanced row assignment across all m parity checks
    base_rows = np.tile(np.arange(m, dtype=np.int32), total_edges // m + 1)[:total_edges]
    rng.shuffle(base_rows)
    grid = base_rows.reshape(k, col_weight)

    # Ensure strictly distinct check rows within every column
    for c in range(k):
        while len(set(grid[c])) < col_weight:
            seen: set[int] = set()
            for j in range(col_weight):
                val = int(grid[c, j])
                if val in seen:
                    c2 = int(rng.integers(0, k))
                    j2 = int(rng.integers(0, col_weight))
                    grid[c, j], grid[c2, j2] = grid[c2, j2], grid[c, j]
                else:
                    seen.add(val)

    # Sort each column's check indices and verify zero duplicate columns in H1
    grid.sort(axis=1)
    seen_cols: set[tuple[int, ...]] = set()
    for c in range(k):
        key = tuple(int(x) for x in grid[c])
        while key in seen_cols:
            j = int(rng.integers(0, col_weight))
            c2 = int(rng.integers(0, k))
            j2 = int(rng.integers(0, col_weight))
            if int(grid[c2, j2]) not in grid[c] and int(grid[c, j]) not in grid[c2]:
                grid[c, j], grid[c2, j2] = grid[c2, j2], grid[c, j]
                grid[c].sort()
                grid[c2].sort()
                key = tuple(int(x) for x in grid[c])
        seen_cols.add(key)

    h1_rows = grid.ravel()
    h1_cols = np.repeat(np.arange(k, dtype=np.int32), col_weight)

    # Bi-diagonal H2 (m x m): H2[i, i] = 1, H2[i, i-1] = 1 for i = 1..m-1
    h2_rows = np.concatenate([np.arange(m, dtype=np.int32), np.arange(1, m, dtype=np.int32)])
    h2_cols = np.concatenate([np.arange(k, k + m, dtype=np.int32), np.arange(k, k + m - 1, dtype=np.int32)])

    all_rows = np.concatenate([h1_rows, h2_rows])
    all_cols = np.concatenate([h1_cols, h2_cols])
    H = sparse.csr_matrix(
        (np.ones(len(all_rows), dtype=np.uint8), (all_rows, all_cols)),
        shape=(m, n),
    )
    H1 = sparse.csr_matrix(
        (np.ones(len(h1_rows), dtype=np.uint8), (h1_rows, h1_cols)),
        shape=(m, k),
    )

    # Fixed bit interleaver spreading systematic & parity bits uniformly across all 255 strands
    perm = rng.permutation(n).astype(np.int32)
    inv_perm = np.argsort(perm).astype(np.int32)
    whitening_mask = np.random.default_rng(seed + 100000).integers(0, 2, size=k, dtype=np.uint8)

    digest = hashlib.sha256()
    digest.update(H.indptr.tobytes())
    digest.update(H.indices.tobytes())
    digest.update(perm.tobytes())
    digest.update(whitening_mask.tobytes())

    return IraLdpcCode(
        anchored=anchored,
        seed=seed,
        col_weight=col_weight,
        n=n,
        k=k,
        m=m,
        bits_per_strand=bits_per_strand,
        H=H,
        H1=H1,
        perm=perm,
        inv_perm=inv_perm,
        whitening_mask=whitening_mask,
        h_sha256=digest.hexdigest(),
    )


def encode_strands(data: bytes, anchored: bool, seed: int = 42, col_weight: int = 4) -> list[str]:
    """Encode 8,815 bytes into 255 176-bp DNA payload strands."""
    if len(data) != PAYLOAD_BYTES:
        raise ValueError(f"Expected {PAYLOAD_BYTES} bytes, got {len(data)}")
    code = build_code(anchored, seed, col_weight)
    u = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    u_w = u ^ code.whitening_mask
    s = np.asarray(code.H1 @ u_w % 2, dtype=np.uint8).ravel()
    p = (np.cumsum(s, dtype=np.int32) % 2).astype(np.uint8)
    cw = np.concatenate([u_w, p])
    # Exact algebraic check: H @ cw == 0 (mod 2)
    if np.any(np.asarray(code.H @ cw % 2).ravel()):
        raise RuntimeError("IRA LDPC encoding failed parity check!")

    interleaved = cw[code.perm].reshape(255, code.bits_per_strand)
    strands: list[str] = []
    for idx in range(255):
        pairs = interleaved[idx].reshape(-1, 2)
        payload = "".join(BASES[int(a) * 2 + int(b)] for a, b in pairs)
        seq = INDEXES[idx] + payload
        if anchored:
            seq = seq[:ANCHOR_POS] + ANCHOR + seq[ANCHOR_POS:]
        assert len(seq) == 176
        strands.append(seq)
    return strands


def unpack_strands(strands: list[str], length: int) -> list[str | None]:
    ordered: list[str | None] = [None] * 255
    for s in strands:
        if len(s) != length or any(c not in BASES for c in s):
            raise ValueError(f"Malformed reconstructed strand of length {len(s)}")
        idx = int("".join(format(BASES.index(c), "02b") for c in s[:4]), 2)
        if idx == 255 or ordered[idx] is not None:
            raise ValueError(f"Invalid or duplicate strand index: {idx}")
        ordered[idx] = s[4:]
    return ordered


def decode_strands(
    strands: list[str],
    anchored: bool,
    *,
    seed: int = 42,
    col_weight: int = 4,
    error_rate: float = 0.02,
    max_iter: int = 100,
    bp_method: str = "product_sum",
    ms_scaling_factor: float = 0.75,
    schedule: str = "serial",
) -> tuple[bytes, dict]:
    """Decode reconstructed strands (168 bp if anchored else 176 bp) via long-block IRA LDPC BP."""
    code = build_code(anchored, seed, col_weight)
    expected_len = 168 if anchored else 176
    ordered = unpack_strands(strands, expected_len)
    missing = [i for i, s in enumerate(ordered) if s is None]

    # Build interleaved received bits and per-bit channel error probabilities
    rx_interleaved = np.zeros((255, code.bits_per_strand), dtype=np.uint8)
    ch_interleaved = np.full((255, code.bits_per_strand), error_rate, dtype=np.float64)
    base_to_bits = {"A": (0, 0), "C": (0, 1), "G": (1, 0), "T": (1, 1)}
    for idx, payload in enumerate(ordered):
        if payload is None:
            ch_interleaved[idx, :] = 0.5
        else:
            bits = rx_interleaved[idx]
            for j, ch in enumerate(payload):
                b0, b1 = base_to_bits[ch]
                bits[2 * j] = b0
                bits[2 * j + 1] = b1

    rx_cw = rx_interleaved.ravel()[code.inv_perm]
    channel = ch_interleaved.ravel()[code.inv_perm].tolist()

    syn = np.asarray(code.H @ rx_cw % 2, dtype=np.uint8).ravel()
    syn_weight = int(syn.sum())
    if syn_weight == 0:
        dec_cw = rx_cw
        converged = True
        iters = 0
    else:
        bp = BpDecoder(
            code.H,
            error_channel=channel,
            max_iter=max_iter,
            bp_method=bp_method,
            ms_scaling_factor=ms_scaling_factor,
            schedule=schedule,
            input_vector_type="syndrome",
        )
        ehat = bp.decode(syn)
        dec_cw = (rx_cw ^ ehat) % 2
        converged = bool(bp.converge)
        iters = int(bp.iter)

    dec_u = dec_cw[: code.k] ^ code.whitening_mask
    decoded = np.packbits(dec_u).tobytes()[:PAYLOAD_BYTES]
    stats = {
        "erasures": len(missing),
        "initial_syndrome_weight": syn_weight,
        "converged": converged,
        "iterations": iters,
        "bp_method": bp_method,
        "schedule": schedule,
        "error_rate_prior": error_rate,
        "code_seed": seed,
        "h_sha256": code.h_sha256,
    }
    return decoded, stats
