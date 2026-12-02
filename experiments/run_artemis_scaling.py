#!/usr/bin/env python3
"""Multi-block pool-size scaling benchmark (N=255 to 10,200 strands) on NASA Artemis II (Fig. 6, Table S8)."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import Levenshtein
import numpy as np
import reedsolo
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import bbs_adapter
import nn_simulator
from pipeline_utils import (
    CLUSTER_BINARY,
    build_clustering_binary,
    make_cluster_config,
    read_clustered_clusters,
    reconstruct_sequence,
)
from reconstruction import split_anchor

ANCHOR = "CTCTGGAA"
ANCHOR_POS = 84
BYTES_PER_BLOCK = 8400  # 42*200 (without) == 40*210 (with), zero padding, 8-nt global header
B2DNA = ("A", "C", "G", "T")
DNA2B = {"A": 0, "C": 1, "G": 2, "T": 3}

BYTE_TO_4NT = [
    B2DNA[(b >> 6) & 3] + B2DNA[(b >> 4) & 3] + B2DNA[(b >> 2) & 3] + B2DNA[b & 3]
    for b in range(256)
]
FOURNT_TO_BYTE = {s: i for i, s in enumerate(BYTE_TO_4NT)}


def whitening_stream(n_bytes: int) -> bytes:
    ks = bytearray()
    ctr = 0
    while len(ks) < n_bytes:
        ks.extend(hashlib.sha256(b"DNAnchors-whitening-v1:" + ctr.to_bytes(4, "big")).digest())
        ctr += 1
    return bytes(ks[:n_bytes])


def xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def encode_blocks(raw_bytes: bytes, n_blocks: int, anchored: bool) -> list[str]:
    expected = n_blocks * BYTES_PER_BLOCK
    assert len(raw_bytes) == expected
    whitened = xor_bytes(raw_bytes, whitening_stream(expected))
    k, nsym, n_rows = (210, 45, 40) if anchored else (200, 55, 42)
    rsc = reedsolo.RSCodec(nsym)
    strands: list[str] = []
    for blk in range(n_blocks):
        chunk = whitened[blk * BYTES_PER_BLOCK : (blk + 1) * BYTES_PER_BLOCK]
        rows = [bytes(rsc.encode(chunk[r * k : (r + 1) * k])) for r in range(n_rows)]
        blk_4nt = BYTE_TO_4NT[blk]
        for col in range(255):
            body = "".join(BYTE_TO_4NT[rows[r][col]] for r in range(n_rows))
            s = blk_4nt + BYTE_TO_4NT[col] + body
            if anchored:
                s = s[:ANCHOR_POS] + ANCHOR + s[ANCHOR_POS:]
            assert len(s) == 176
            strands.append(s)
    return strands


def decode_blocks(reconstructed_with_sizes: list[tuple[str, int]], n_blocks: int, anchored: bool) -> tuple[bytes | None, dict]:
    expected_len = 168 if anchored else 176
    k, nsym, n_rows = (210, 45, 40) if anchored else (200, 55, 42)
    slots: list[list[tuple[int, str] | None]] = [[None] * 255 for _ in range(n_blocks)]
    invalid_header = invalid_len = collisions = 0
    for seq, cl_size in reconstructed_with_sizes:
        if len(seq) != expected_len or any(c not in DNA2B for c in seq):
            invalid_len += 1
            continue
        blk = FOURNT_TO_BYTE.get(seq[0:4], -1)
        col = FOURNT_TO_BYTE.get(seq[4:8], -1)
        if not (0 <= blk < n_blocks and 0 <= col < 255):
            invalid_header += 1
            continue
        prev = slots[blk][col]
        if prev is None:
            slots[blk][col] = (cl_size, seq[8:])
        else:
            collisions += 1
            if cl_size > prev[0]:
                slots[blk][col] = (cl_size, seq[8:])

    rsc = reedsolo.RSCodec(nsym)
    out_whitened = bytearray()
    blocks_ok = 0
    total_erasures = 0
    max_block_erasures = 0
    for blk in range(n_blocks):
        erase_pos = [c for c in range(255) if slots[blk][c] is None]
        total_erasures += len(erase_pos)
        max_block_erasures = max(max_block_erasures, len(erase_pos))
        block_bytes = bytearray()
        block_failed = False
        for r in range(n_rows):
            row = bytearray(255)
            for c in range(255):
                entry = slots[blk][c]
                if entry is not None:
                    row[c] = FOURNT_TO_BYTE[entry[1][4 * r : 4 * (r + 1)]]
            try:
                dec = rsc.decode(bytes(row), erase_pos=erase_pos)[0]
                if len(dec) != k:
                    block_failed = True
                    break
                block_bytes.extend(dec)
            except Exception:
                block_failed = True
                break
        if not block_failed:
            blocks_ok += 1
            out_whitened.extend(block_bytes)
        else:
            out_whitened.extend(b"\x00" * BYTES_PER_BLOCK)

    stats = {
        "blocks_ok": blocks_ok,
        "total_blocks": n_blocks,
        "invalid_len": invalid_len,
        "invalid_header": invalid_header,
        "collisions": collisions,
        "mean_erasures_per_block": round(total_erasures / n_blocks, 3),
        "max_erasures_in_block": max_block_erasures,
    }
    if blocks_ok == n_blocks:
        return xor_bytes(bytes(out_whitened), whitening_stream(n_blocks * BYTES_PER_BLOCK)), stats
    return None, stats


@torch.no_grad()
def generate_grouped_reads(clean_strands: list[str], coverage: int, seed: int, device: str = "cuda") -> list[list[str]]:
    model, _ = nn_simulator.load_seq2seq_model(
        nn_simulator.DEFAULT_NN_DIR, nn_simulator.DEFAULT_MODEL_DIR, device
    )
    dev = next(model.parameters()).device
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    encode = {"A": 4, "T": 5, "C": 6, "G": 7}
    rng = random.Random(seed + 7919)
    min_len, max_len = 140, 212
    grouped: list[list[str]] = []
    batch_size = 510
    for start in range(0, len(clean_strands), batch_size):
        batch = clean_strands[start : start + batch_size]
        max_in = max(len(s) for s in batch) + 2
        toks = [[1] + [encode[c] for c in s] + [2] + [0] * (max_in - len(s) - 2) for s in batch]
        enc_inp = torch.tensor(toks, dtype=torch.long, device=dev)
        enc_out, _ = model.encoder(enc_inp)
        B = enc_out.shape[0]
        enc_len = torch.tensor([enc_out.shape[1]], dtype=torch.long, device=dev)
        chunk_cov = max(1, min(coverage, 2048 // max(1, B)))
        per_strand: list[list[str]] = [[] for _ in range(B)]
        done = 0
        while done < coverage:
            cur = min(chunk_cov, coverage - done)
            e_out = enc_out.repeat_interleave(cur, dim=0)
            N = e_out.shape[0]
            model.decoder.attn.reset()
            context = torch.zeros(N, model.decoder.attn_dim, device=dev)
            hs = None
            cur_tok = torch.ones(N, dtype=torch.long, device=dev)
            generated = torch.empty((N, max_len), dtype=torch.long, device=dev)
            finished = torch.zeros(N, dtype=torch.bool, device=dev)
            for step in range(max_len):
                emb = model.decoder.emb(cur_tok)
                out, hs, context, _ = model.decoder.forward_step(emb, hs, context, e_out, enc_len)
                probs = torch.softmax(model.lm_head(out), dim=1)
                nxt = torch.multinomial(probs, 1).squeeze(1)
                generated[:, step] = nxt
                cur_tok = nxt
                if step + 1 >= min_len:
                    finished |= (nxt == 2) | (nxt == 0)
                    if finished.all():
                        if step + 1 < max_len:
                            generated[:, step + 1 :] = 0
                        break
            gen_cpu = generated.cpu().tolist()
            for b_idx in range(B):
                base_idx = b_idx * cur
                for c_idx in range(cur):
                    per_strand[b_idx].append(
                        nn_simulator._detokenize_dna([1] + gen_cpu[base_idx + c_idx], min_len, max_len, rng)
                    )
            done += cur
        grouped.extend(per_strand)
    return grouped


def _ens_worker(job):
    reads, anchored = job
    if anchored:
        splits = [x for r in reads if (x := split_anchor(r)) is not None]
        if not splits:
            return "A" * 168, 0, len(reads)
        lefts = [x[0] for x in splits]
        rights = [x[1] for x in splits]
        c_d = reconstruct_sequence(list(lefts), 84, 0) + reconstruct_sequence(list(rights), 84, 0)
        c_p = reconstruct_sequence(list(lefts), 84, 2) + reconstruct_sequence(list(rights), 84, 2)
        f_d = c_d[:84] + ANCHOR + c_d[84:]
        f_p = c_p[:84] + ANCHOR + c_p[84:]
        cand = (
            c_d
            if sum(Levenshtein.distance(f_d, r) for r in reads)
            <= sum(Levenshtein.distance(f_p, r) for r in reads)
            else c_p
        )
        return cand, len(splits), len(reads)
    c_d = reconstruct_sequence(list(reads), 176, 0)
    c_p = reconstruct_sequence(list(reads), 176, 2)
    cand = (
        c_d
        if sum(Levenshtein.distance(c_d, r) for r in reads)
        <= sum(Levenshtein.distance(c_p, r) for r in reads)
        else c_p
    )
    return cand, 0, len(reads)


def run_probe(
    reads_prefix: list[str],
    n_blocks: int,
    anchored: bool,
    algo: str,
    seed: int,
    expected_sha256: str,
    pool_exec: ProcessPoolExecutor,
    work_dir: Path,
    threads: int,
) -> dict:
    n_strands = n_blocks * 255
    t0 = time.perf_counter()
    (work_dir / "NoisyStrands.txt").write_text("\n".join(reads_prefix) + "\n", encoding="ascii")
    make_cluster_config(
        work_dir / "clustering_config.cfg",
        profile="nanopore",
        expected_strands=n_strands,
        strand_length=176,
        hash_minus_anchor=5 if n_strands >= 2040 else 4,
    )

    env = os.environ.copy()
    env.update(DNANCHORS_CLUSTER_SEED=str(seed), DNANCHORS_CLUSTER_THREADS=str(threads))
    subprocess.run(
        [str(CLUSTER_BINARY)],
        cwd=work_dir,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=600,
    )
    t_cluster = time.perf_counter() - t0

    all_clusters = read_clustered_clusters(work_dir / "ClusteredStrands.txt")
    all_clusters.sort(key=len, reverse=True)
    selected = [cl[:100] for cl in all_clusters[:n_strands]]
    cl_sizes = [len(cl) for cl in selected]

    t1 = time.perf_counter()
    anchor_hits = 0
    anchor_total_reads = 0
    if algo == "bbs":
        if anchored:
            for cl in selected:
                anchor_total_reads += len(cl)
                for r in cl:
                    if split_anchor(r) is not None:
                        anchor_hits += 1
        strands, split_fail, _ = bbs_adapter.reconstruct(
            selected, anchored, workers=threads, timeout=600, work=work_dir / "bbs"
        )
    else:
        out_ens = list(pool_exec.map(_ens_worker, [(cl, anchored) for cl in selected], chunksize=32))
        strands = [x[0] for x in out_ens]
        anchor_hits = sum(x[1] for x in out_ens)
        anchor_total_reads = sum(x[2] for x in out_ens)
        split_fail = sum(1 for x in out_ens if anchored and x[1] == 0)
    t_recon = time.perf_counter() - t1

    t2 = time.perf_counter()
    decoded, dec_stats = decode_blocks(list(zip(strands, cl_sizes)), n_blocks, anchored)
    t_dec = time.perf_counter() - t2

    success = decoded is not None and hashlib.sha256(decoded).hexdigest() == expected_sha256
    return {
        "success": success,
        "n_clusters_raw": len(all_clusters),
        "n_clusters_selected": len(selected),
        "anchor_split_rate_pct": round(100.0 * anchor_hits / anchor_total_reads, 3)
        if (anchored and anchor_total_reads)
        else None,
        "split_fail_clusters": split_fail,
        "decode_stats": dec_stats,
        "t_cluster_s": round(t_cluster, 3),
        "t_recon_s": round(t_recon, 3),
        "t_decode_s": round(t_dec, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=REPO_ROOT / "data/inputs/artemis2_home_in_distance.jpg")
    p.add_argument("--output", type=Path, default=REPO_ROOT / "outputs/artemis_scaling_results.json")
    p.add_argument("--blocks", type=int, nargs="+", default=[1, 8, 20, 40])
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--algorithms", nargs="+", choices=["bbs", "ensemble"], default=["bbs", "ensemble"])
    p.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    build_clustering_binary()
    raw_full = args.input.read_bytes()
    max_blocks = max(args.blocks)
    assert len(raw_full) >= max_blocks * BYTES_PER_BLOCK
    raw_full = raw_full[: max_blocks * BYTES_PER_BLOCK]
    full_sha = hashlib.sha256(raw_full).hexdigest()
    print(f"Loaded input archive: {len(raw_full)} B ({max_blocks} blocks), SHA-256={full_sha}")

    strands_wo_full = encode_blocks(raw_full, max_blocks, anchored=False)
    strands_wi_full = encode_blocks(raw_full, max_blocks, anchored=True)
    d_wo, _ = decode_blocks([(s, 10) for s in strands_wo_full], max_blocks, anchored=False)
    d_wi, _ = decode_blocks([(s[:84] + s[92:], 10) for s in strands_wi_full], max_blocks, anchored=True)
    assert d_wo == raw_full and d_wi == raw_full

    seeds = [20262140 + 1000 * i for i in range(args.runs)]
    max_cov = 22
    cov_grid = list(range(6, max_cov + 1))
    scale_shas = {b: hashlib.sha256(raw_full[: b * BYTES_PER_BLOCK]).hexdigest() for b in args.blocks}

    results: dict = {
        "artifact": {
            "name": "NASA Artemis II — Home in the Distance (art002e020922, 6 April 2026)",
            "bytes_full": len(raw_full),
            "sha256_full": full_sha,
            "bytes_per_block": BYTES_PER_BLOCK,
            "address_nt": 8,
            "without_code": "RS(255,200), 42 B/strand, 55 parity",
            "with_code": "RS(255,210), 40 B/strand, 45 parity + 8 nt anchor CTCTGGAA",
        },
        "scales": {
            str(b * 255): {"n_blocks": b, "bytes": b * BYTES_PER_BLOCK, **{a: [] for a in args.algorithms}}
            for b in args.blocks
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.threads, mp_context=multiprocessing.get_context("fork")) as pool_exec:
        for run_idx, seed in enumerate(seeds, 1):
            print(f"\n=== Paired Run {run_idx}/{len(seeds)} (seed={seed}) ===", flush=True)
            grouped_wo = generate_grouped_reads(strands_wo_full, max_cov, seed=seed, device=args.device)
            grouped_wi = generate_grouped_reads(strands_wi_full, max_cov, seed=seed, device=args.device)

            for b in args.blocks:
                n_strands = b * 255
                pool_wo = [r for cl in grouped_wo[:n_strands] for r in cl]
                pool_wi = [r for cl in grouped_wi[:n_strands] for r in cl]
                random.Random(seed + 17 * b).shuffle(pool_wo)
                random.Random(seed + 17 * b).shuffle(pool_wi)

                for algo in args.algorithms:
                    run_rec: dict = {"run": run_idx, "seed": seed}
                    for variant, pool, anchored in (("without-anchors", pool_wo, False), ("with-anchors", pool_wi, True)):
                        found_cov = found_meta = None
                        for cov in cov_grid:
                            with tempfile.TemporaryDirectory() as td:
                                meta = run_probe(
                                    pool[: cov * n_strands], b, anchored, algo, seed, scale_shas[b], pool_exec, Path(td), args.threads
                                )
                            if meta["success"]:
                                found_cov, found_meta = cov, meta
                                break
                        run_rec[variant] = {"min_coverage": found_cov, "meta": found_meta}
                    results["scales"][str(n_strands)][algo].append(run_rec)
                    print(
                        f"  N={n_strands:5d} | {algo:8s} | {run_rec['without-anchors']['min_coverage']}x -> "
                        f"{run_rec['with-anchors']['min_coverage']}x",
                        flush=True,
                    )
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")

    summary: dict = {}
    for b in args.blocks:
        n_key = str(b * 255)
        summary[n_key] = {"n_blocks": b, "bytes": b * BYTES_PER_BLOCK}
        for algo in args.algorithms:
            runs = results["scales"][n_key][algo]
            wo_vals = [r["without-anchors"]["min_coverage"] for r in runs]
            wi_vals = [r["with-anchors"]["min_coverage"] for r in runs]
            anc_rates = [r["with-anchors"]["meta"]["anchor_split_rate_pct"] for r in runs if r["with-anchors"]["meta"]]
            t_cls = [r["with-anchors"]["meta"]["t_cluster_s"] for r in runs if r["with-anchors"]["meta"]]
            t_rcs = [r["with-anchors"]["meta"]["t_recon_s"] for r in runs if r["with-anchors"]["meta"]]
            wo_m, wo_sd = float(np.mean(wo_vals)), float(np.std(wo_vals, ddof=1)) if len(wo_vals) > 1 else 0.0
            wi_m, wi_sd = float(np.mean(wi_vals)), float(np.std(wi_vals, ddof=1)) if len(wi_vals) > 1 else 0.0
            summary[n_key][algo] = {
                "without_mean": round(wo_m, 3),
                "without_sd": round(wo_sd, 3),
                "with_mean": round(wi_m, 3),
                "with_sd": round(wi_sd, 3),
                "relative_reduction_pct": round(100.0 * (wo_m - wi_m) / wo_m, 2),
                "wins": sum(1 for a, c in zip(wo_vals, wi_vals) if c < a),
                "ties": sum(1 for a, c in zip(wo_vals, wi_vals) if c == a),
                "losses": sum(1 for a, c in zip(wo_vals, wi_vals) if c > a),
                "without_runs": wo_vals,
                "with_runs": wi_vals,
                "mean_anchor_split_rate_pct": round(float(np.mean(anc_rates)), 3),
                "mean_cluster_s": round(float(np.mean(t_cls)), 3),
                "mean_recon_s": round(float(np.mean(t_rcs)), 3),
            }
    results["summary"] = summary
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    print(f"Saved scaling results -> {args.output}")


if __name__ == "__main__":
    main()
