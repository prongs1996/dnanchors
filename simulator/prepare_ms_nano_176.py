#!/usr/bin/env python3
"""Prepare a 176-bp Nanopore training/validation/test dataset from Microsoft Nanopore.

Splits the 10,000 Microsoft Nanopore clusters strictly by cluster ID so that
train, valid, and test share ZERO source reference strands. Within each split,
176-bp (ref, read) pairs are constructed by edit-aligned splicing of two
independent 110-bp Nanopore pairs:
    ref_176 = ref_A[:cut] + ref_B[cut - 66 : 110]
    read_176 = aligned_slice(ref_A, read_A, 0, cut) + aligned_slice(ref_B, read_B, cut - 66, 110)
preserving genuine 5' and 3' end profiles and flat interior Nanopore errors.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import Levenshtein
import numpy as np

DEFAULT_SRC = Path("data/Microsoft_Nanopore_110")  # Pass --src pointing to Microsoft Centers.txt & Clusters.txt
DEFAULT_OUT = Path(__file__).resolve().parent / "data/Microsoft_Nanopore_176"


def load_ms_nano(src_dir: Path) -> tuple[list[str], list[list[str]]]:
    centers = [l.strip() for l in (src_dir / "Centers.txt").read_text().splitlines() if l.strip()]
    clusters: list[list[str]] = []
    cur: list[str] | None = None
    with (src_dir / "Clusters.txt").open() as f:
        for line in f:
            s = line.strip()
            if s.startswith("="):
                if cur is not None:
                    clusters.append(cur)
                cur = []
            elif s:
                assert cur is not None
                cur.append(s)
    if cur is not None:
        clusters.append(cur)
    assert len(centers) == len(clusters), (len(centers), len(clusters))
    assert {len(c) for c in centers} == {110}
    return centers, clusters


def slice_aligned(ref: str, read: str, r_start: int, r_end: int, include_right_end_ins: bool) -> str:
    """Return the read substring aligned to ref[r_start:r_end]."""
    ops = Levenshtein.opcodes(ref, read)
    out: list[str] = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "insert":
            if r_start <= i1 < r_end or (include_right_end_ins and i1 == r_end):
                out.append(read[j1:j2])
        elif tag == "delete":
            continue
        else:  # equal or replace (i2 - i1 == j2 - j1)
            lo = max(i1, r_start)
            hi = min(i2, r_end)
            if lo < hi:
                out.append(read[j1 + (lo - i1) : j1 + (hi - i1)])
    return "".join(out)


def splice_pair(ref_a: str, read_a: str, ref_b: str, read_b: str, cut: int = 88) -> tuple[str, str]:
    """Splice two 110-bp pairs into one 176-bp pair: ref_a[:cut] + ref_b[cut-66:110]."""
    b_start = cut - 66  # len(ref_a[:cut]) + len(ref_b[b_start:110]) = cut + (110 - cut + 66) = 176
    assert 10 <= cut <= 100 and 10 <= b_start <= 100
    ref = ref_a[:cut] + ref_b[b_start:]
    assert len(ref) == 176
    left = slice_aligned(ref_a, read_a, 0, cut, include_right_end_ins=False)
    right = slice_aligned(ref_b, read_b, b_start, len(ref_b), include_right_end_ins=True)
    return ref, left + right


def audit_split(name: str, data: dict[str, dict], max_n: int = 5000, seed: int = 0) -> dict:
    pairs = [(v["ref"], r) for v in data.values() for r in v["syn"]]
    rng = random.Random(seed)
    sample = rng.sample(pairs, min(len(pairs), max_n))
    pos_s = np.zeros(176, dtype=np.float64)
    pos_d = np.zeros(176, dtype=np.float64)
    pos_i = np.zeros(177, dtype=np.float64)
    lens: list[int] = []
    eds: list[int] = []
    for ref, read in sample:
        lens.append(len(read))
        ops = Levenshtein.editops(ref, read)
        eds.append(len(ops))
        for op, rpos, _ in ops:
            if op == "replace":
                pos_s[rpos] += 1
            elif op == "delete":
                pos_d[rpos] += 1
            elif op == "insert":
                pos_i[rpos] += 1
    n = len(sample)
    pos_tot = (pos_s + pos_d + pos_i[:176]) / n
    stats = {
        "name": name,
        "clusters": len(data),
        "total_reads": len(pairs),
        "audited_reads": n,
        "mean_len": float(np.mean(lens)),
        "std_len": float(np.std(lens)),
        "min_len": int(min(lens)),
        "max_len": int(max(lens)),
        "mean_ed": float(np.mean(eds)),
        "sub_pct": float(100.0 * pos_s.sum() / (n * 176)),
        "ins_pct": float(100.0 * pos_i.sum() / (n * 176)),
        "del_pct": float(100.0 * pos_d.sum() / (n * 176)),
        "total_pct": float(100.0 * (pos_s.sum() + pos_i.sum() + pos_d.sum()) / (n * 176)),
        "quarter_pct": [float(round(100.0 * pos_tot[k * 44 : (k + 1) * 44].mean(), 3)) for k in range(4)],
        "seam_83_92_pct": [float(round(100.0 * pos_tot[p], 3)) for p in range(83, 93)],
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-valid-clusters", type=int, default=1000)
    parser.add_argument("--n-test-clusters", type=int, default=1000)
    parser.add_argument("--valid-reads-per-cluster", type=int, default=10)
    parser.add_argument("--test-reads-per-cluster", type=int, default=12)
    parser.add_argument("--n-train-pairs", type=int, default=240000)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    centers, clusters = load_ms_nano(args.src)

    # Clusters with >= 12 reads for valid/test pairing so every valid/test 176-bp cluster has >= 12 reads
    eligible = [i for i, cl in enumerate(clusters) if len(cl) >= max(args.valid_reads_per_cluster, args.test_reads_per_cluster)]
    rng.shuffle(eligible)
    need_valid_src = 2 * args.n_valid_clusters
    need_test_src = 2 * args.n_test_clusters
    assert len(eligible) >= need_valid_src + need_test_src, (len(eligible), need_valid_src + need_test_src)

    test_src = eligible[:need_test_src]
    valid_src = eligible[need_test_src : need_test_src + need_valid_src]
    used = set(test_src) | set(valid_src)
    train_src = [i for i, cl in enumerate(clusters) if i not in used and len(cl) >= 1]
    assert not (set(train_src) & set(valid_src))
    assert not (set(train_src) & set(test_src))
    assert not (set(valid_src) & set(test_src))

    print(f"Source cluster split (strictly disjoint): train={len(train_src)}, valid={len(valid_src)}, test={len(test_src)}")

    def build_paired_clusters(src_ids: list[int], reads_per_cluster: int, fixed_cut: int | None) -> dict[str, dict]:
        out: dict[str, dict] = {}
        n_pairs = len(src_ids) // 2
        for idx in range(n_pairs):
            a = src_ids[2 * idx]
            b = src_ids[2 * idx + 1]
            cut = fixed_cut if fixed_cut is not None else rng.randint(76, 100)
            reads_a = rng.sample(clusters[a], reads_per_cluster)
            reads_b = rng.sample(clusters[b], reads_per_cluster)
            ref_176 = centers[a][:cut] + centers[b][cut - 66 :]
            syn = []
            for ra, rb in zip(reads_a, reads_b):
                r, noisy = splice_pair(centers[a], ra, centers[b], rb, cut=cut)
                assert r == ref_176
                if set(noisy) <= set("ACGT") and 140 <= len(noisy) <= 212:
                    syn.append(noisy)
            # Ensure exact reads_per_cluster if any extreme outlier was filtered
            while len(syn) < reads_per_cluster:
                ra = rng.choice(clusters[a])
                rb = rng.choice(clusters[b])
                _, noisy = splice_pair(centers[a], ra, centers[b], rb, cut=cut)
                if set(noisy) <= set("ACGT") and 140 <= len(noisy) <= 212:
                    syn.append(noisy)
            out[str(idx + 1)] = {"ref": ref_176, "syn": syn}
        return out

    # Test & valid use randomized interior cut in [76, 100] per cluster (fixed within a cluster)
    # so there is no single fixed splice coordinate across clusters.
    test_data = build_paired_clusters(test_src, args.test_reads_per_cluster, fixed_cut=None)
    valid_data = build_paired_clusters(valid_src, args.valid_reads_per_cluster, fixed_cut=None)

    # Train: build 240,000 diverse (ref_176, read_176) pairs grouped into 24,000 clusters x 10 reads
    # (or individual pairs; S2sDataset flattens all (ref, syn) pairs)
    # Let's make 12,000 unique spliced 176-bp train refs x 20 reads each (or sampling pairs with random cut)
    train_data: dict[str, dict] = {}
    train_weights = [len(clusters[i]) for i in train_src]
    n_train_refs = 12000
    reads_per_train_ref = args.n_train_pairs // n_train_refs
    cid = 1
    while cid <= n_train_refs:
        a, b = rng.choices(train_src, weights=train_weights, k=2)
        if a == b:
            continue
        cut = rng.randint(76, 100)
        ref_176 = centers[a][:cut] + centers[b][cut - 66 :]
        syn = []
        attempts = 0
        while len(syn) < reads_per_train_ref and attempts < reads_per_train_ref * 3:
            attempts += 1
            ra = rng.choice(clusters[a])
            rb = rng.choice(clusters[b])
            _, noisy = splice_pair(centers[a], ra, centers[b], rb, cut=cut)
            if set(noisy) <= set("ACGT") and 140 <= len(noisy) <= 212:
                syn.append(noisy)
        if syn:
            train_data[str(cid)] = {"ref": ref_176, "syn": syn}
            cid += 1

    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in [("train", train_data), ("valid", valid_data), ("test", test_data)]:
        path = args.out / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="ascii")
        print(f"Wrote {path} ({len(payload)} clusters, {sum(len(v['syn']) for v in payload.values())} reads)")

    meta = {
        "source": str(args.src),
        "seed": args.seed,
        "ref_length": 176,
        "cut_range": [76, 100],
        "disjoint_source_clusters": {
            "train": len(train_src),
            "valid": len(valid_src),
            "test": len(test_src),
        },
        "audits": {
            "train": audit_split("train", train_data, max_n=10000, seed=1),
            "valid": audit_split("valid", valid_data, max_n=10000, seed=2),
            "test": audit_split("test", test_data, max_n=10000, seed=3),
        },
    }
    (args.out / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="ascii")
    print(json.dumps(meta["audits"], indent=2))


if __name__ == "__main__":
    main()
