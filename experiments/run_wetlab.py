#!/usr/bin/env python3
"""Real wet-lab paired anchor experiments for RS and long-block IRA LDPC coset-replay.

Supports two read sources:
  1. Packaged exact 10-run wet-lab read sets (default: data/wetlab_reads/*.jsonl.gz),
     enabling immediate bit-for-bit reproduction of Fig. 4, Table 2, Table S4, and Fig. S2
     directly from this repository without downloading multi-gigabyte FASTQ/TSV archives.
  2. Full extracted TSV caches (--cache-root) or full error-matching pools (--matched-root)
     for users with the complete raw Oxford Nanopore payload datasets.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import mmap
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from ldpc import BpDecoder

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matched_sampling
from codec import INDEXES, decode as rs_decode
from ldpc_ira_codec import (
    ANCHOR,
    ANCHOR_POS,
    PAYLOAD_BYTES,
    build_code,
    encode_strands,
    unpack_strands,
)
from pipeline_utils import (
    CLUSTER_BINARY,
    build_clustering_binary,
    make_cluster_config,
    read_clustered_clusters,
    reassign_reconstructed_prefixes,
    select_largest_clusters,
)
from reconstruction import reconstruct

VARIANTS = ("without-anchors", "with-anchors")
INPUT_FILE = REPO_ROOT / "data/inputs/baba_smol.jpg"
DEFAULT_PACKAGED_DIR = REPO_ROOT / "data/wetlab_reads"
BASE_TO_BITS = {"A": (0, 0), "C": (0, 1), "G": (1, 0), "T": (1, 1)}

REF_FILES = {
    ("rs", "without-anchors"): REPO_ROOT / "data/references/rs_without_anchors_216nt.txt",
    ("rs", "with-anchors"): REPO_ROOT / "data/references/rs_with_anchors_216nt.txt",
    ("ldpc", "without-anchors"): REPO_ROOT / "data/references/ldpc_without_anchors_176nt.txt",
    ("ldpc", "with-anchors"): REPO_ROOT / "data/references/ldpc_with_anchors_176nt.txt",
}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="ascii")
    tmp.replace(path)


def frozen(path: Path, expected: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="ascii")) != expected:
            raise RuntimeError(f"Inputs/settings changed: {path}. Use a new output directory.")
    else:
        write_json(path, expected)


def physical_references(codec: str, variant: str) -> list[str]:
    anchored = variant == "with-anchors"
    lines = REF_FILES[(codec, variant)].read_text(encoding="ascii").splitlines()
    if codec == "rs":
        payloads = [s.strip()[20:-20] for s in lines if s.strip()]
    else:
        payloads = [s.strip() for s in lines if s.strip()]
    assert len(payloads) == 255 and {len(s) for s in payloads} == {176}
    if anchored:
        assert all(s[ANCHOR_POS : ANCHOR_POS + 8] == ANCHOR for s in payloads)
    return payloads


def strands_to_bit_matrix(strands_no_anchor: list[str]) -> np.ndarray:
    expected_len = len(strands_no_anchor[0])
    ordered = unpack_strands(strands_no_anchor, expected_len)
    bits_per_strand = (expected_len - 4) * 2
    mat = np.zeros((255, bits_per_strand), dtype=np.uint8)
    for idx, payload in enumerate(ordered):
        assert payload is not None
        row = mat[idx]
        for j, ch in enumerate(payload):
            b0, b1 = BASE_TO_BITS[ch]
            row[2 * j] = b0
            row[2 * j + 1] = b1
    return mat


def decode_ldpc_coset_replay(
    reconstructed_strands: list[str],
    anchored: bool,
    *,
    phys_bit_matrix: np.ndarray,
    ira_bit_matrix: np.ndarray,
    matrix_seed: int,
    col_weight: int = 4,
    error_rate: float = 0.02,
    max_iter: int = 100,
    bp_method: str = "product_sum",
    ms_scaling_factor: float = 0.75,
    schedule: str = "serial",
) -> tuple[bytes, dict]:
    code = build_code(anchored, seed=matrix_seed, col_weight=col_weight)
    expected_len = 168 if anchored else 176
    ordered = unpack_strands(reconstructed_strands, expected_len)
    missing = [i for i, s in enumerate(ordered) if s is None]

    coset_mask = phys_bit_matrix ^ ira_bit_matrix
    y_ira_interleaved = np.zeros((255, code.bits_per_strand), dtype=np.uint8)
    ch_interleaved = np.full((255, code.bits_per_strand), error_rate, dtype=np.float64)

    for idx, payload in enumerate(ordered):
        if payload is None:
            ch_interleaved[idx, :] = 0.5
        else:
            row = np.empty(code.bits_per_strand, dtype=np.uint8)
            for j, ch in enumerate(payload):
                b0, b1 = BASE_TO_BITS[ch]
                row[2 * j] = b0
                row[2 * j + 1] = b1
            y_ira_interleaved[idx] = row ^ coset_mask[idx]

    rx_cw = y_ira_interleaved.ravel()[code.inv_perm]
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
    return decoded, {
        "mode": "wetlab-coset-replay",
        "erasures": len(missing),
        "initial_syndrome_weight": syn_weight,
        "converged": converged,
        "iterations": iters,
        "bp_method": bp_method,
        "schedule": schedule,
        "error_rate_prior": error_rate,
        "code_seed": matrix_seed,
        "h_sha256": code.h_sha256,
    }


def load_packaged_run(packaged_dir: Path, codec: str, dataset: str, variant: str, run: int, seed: int) -> tuple[list[str], dict]:
    tag = f"{codec}_{dataset}_{variant}_10runs.jsonl.gz"
    path = packaged_dir / tag
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing packaged wet-lab read file: {path}. Provide --cache-root/--matched-root for full pools."
        )
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line in f:
            rec = json.loads(line)
            if int(rec["run"]) == run:
                if int(rec["seed"]) != seed:
                    raise ValueError(
                        f"Packaged seed mismatch for run {run}: file has {rec['seed']}, requested {seed}"
                    )
                reads = rec["reads"]
                return reads, {
                    "sampling_mode": f"packaged-{dataset}",
                    "source_file": path.name,
                    "sampled_reads": len(reads),
                }
    raise ValueError(f"Run {run} not found in {path}")


def sample_real_original(cache_root: Path, codec: str, variant: str, seed: int, cap: int) -> tuple[list[str], dict]:
    cache = cache_root / codec
    meta = json.loads((cache / f"{variant}.json").read_text(encoding="ascii"))
    offsets = np.load(cache / f"{variant}.offsets.npy", mmap_mode="r")
    total = int(meta["count"])
    n = min(cap, total)
    chosen = random.Random(seed).sample(range(total), n)
    reads: list[str] = []
    ordinals: list[int] = []
    with open(meta["path"], "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for i in chosen:
            mm.seek(int(offsets[i]))
            record, payload = mm.readline().decode("ascii").rstrip("\n").split("\t")
            reads.append(payload)
            ordinals.append(int(record))
    return reads, {
        "sampling_mode": "original-uniform-without-replacement",
        "index_sha256": meta["sha256"],
        "available_reads": total,
        "sampled_reads": n,
        "original_record_ordinals_in_sample_order": ordinals,
    }


def preflight(codec: str, matrix_base_seed: int, runs: int, col_weight: int) -> dict:
    original = INPUT_FILE.read_bytes()
    assert len(original) == 8815
    checks = {}
    if codec == "rs":
        for variant in VARIANTS:
            anchored = variant == "with-anchors"
            refs = physical_references("rs", variant)
            strands = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in refs] if anchored else refs
            decoded, stats = rs_decode(strands, "rs", anchored)
            assert decoded == original, (variant, stats)
            checks[f"rs/{variant}"] = {"clean_decode": True, "sha256": hashlib.sha256(decoded).hexdigest()}
    else:
        for variant in VARIANTS:
            anchored = variant == "with-anchors"
            phys_refs = physical_references("ldpc", variant)
            phys_codec = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in phys_refs] if anchored else phys_refs
            phys_mat = strands_to_bit_matrix(phys_codec)
            for run in range(1, runs + 1):
                mseed = matrix_base_seed + run - 1
                ira_refs = encode_strands(original, anchored, seed=mseed, col_weight=col_weight)
                ira_codec = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in ira_refs] if anchored else ira_refs
                ira_mat = strands_to_bit_matrix(ira_codec)
                dec, st = decode_ldpc_coset_replay(
                    phys_codec,
                    anchored,
                    phys_bit_matrix=phys_mat,
                    ira_bit_matrix=ira_mat,
                    matrix_seed=mseed,
                    col_weight=col_weight,
                )
                assert dec == original and st["initial_syndrome_weight"] == 0, (run, variant, st)
                if run == 1:
                    dec_e, st_e = decode_ldpc_coset_replay(
                        phys_codec[20:],
                        anchored,
                        phys_bit_matrix=phys_mat,
                        ira_bit_matrix=ira_mat,
                        matrix_seed=mseed,
                        col_weight=col_weight,
                    )
                    assert dec_e == original and st_e["erasures"] == 20 and st_e["converged"] is True
            checks[f"ldpc_coset/{variant}"] = {"clean_decode_all_seeds": True, "erasure_20_check": True}

    build_dir = CLUSTER_BINARY.parent
    build_dir.mkdir(parents=True, exist_ok=True)
    with (build_dir / ".build.lock").open("w") as build_lock:
        fcntl.flock(build_lock, fcntl.LOCK_EX)
        build_clustering_binary()
    checks["cluster_binary"] = str(CLUSTER_BINARY)
    return checks


def trial(
    reads: list[str],
    n: int,
    codec: str,
    variant: str,
    phys_refs: list[str],
    phys_bit_matrix: np.ndarray | None,
    ira_bit_matrix: np.ndarray | None,
    matrix_seed: int,
    cluster_seed: int,
    folder: Path,
    args: argparse.Namespace,
) -> dict:
    folder = folder / f"reads_{n:06d}"
    result_path = folder / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="ascii"))

    folder.mkdir(parents=True, exist_ok=True)
    work = folder / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    (work / "NoisyStrands.txt").write_text("\n".join(reads[:n]) + "\n", encoding="ascii")
    make_cluster_config(work / "clustering_config.cfg", profile="nanopore")

    env = os.environ.copy()
    env.update(DNANCHORS_CLUSTER_SEED=str(cluster_seed), DNANCHORS_CLUSTER_THREADS="1")
    began = time.monotonic()
    stage_started = began
    timings: dict[str, float] = {}

    with (folder / "trial.log").open("w", encoding="ascii") as log:
        subprocess.run(
            [str(CLUSTER_BINARY)],
            cwd=work,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=args.trial_timeout,
        )
    timings["clustering"] = time.monotonic() - stage_started
    stage_started = time.monotonic()

    stats = select_largest_clusters(
        work / "ClusteredStrands.txt",
        work / "SelectedClusters.txt",
        work / "votes.json",
        255,
        args.reads_per_cluster,
    )
    clusters = read_clustered_clusters(work / "SelectedClusters.txt")
    timings["selection"] = time.monotonic() - stage_started
    stage_started = time.monotonic()

    anchored = variant == "with-anchors"
    reconstruction_stats = None
    if args.algorithm == "bbs":
        from bbs_adapter import reconstruct as bbs_reconstruct

        strands, split_failures, reconstruction_stats = bbs_reconstruct(
            clusters, anchored, args.reconstruction_workers, args.trial_timeout, work / "bbs"
        )
    else:
        strands, split_failures = reconstruct(clusters, anchored, args.algorithm, args.reconstruction_workers)
    timings["reconstruction"] = time.monotonic() - stage_started
    stage_started = time.monotonic()

    reconstructed = work / "ReconstructedStrands.txt"
    reconstructed.write_text("\n".join(strands) + "\n", encoding="ascii")
    assignment = reassign_reconstructed_prefixes(reconstructed, work / "votes.json", INDEXES)
    timings["index_assignment"] = time.monotonic() - stage_started
    stage_started = time.monotonic()

    reconstructed_strands = reconstructed.read_text(encoding="ascii").splitlines()
    invalid_bbs = sum(any(b not in "ACGT" for b in s) for s in reconstructed_strands) if args.algorithm == "bbs" else 0
    if invalid_bbs:
        reconstructed_strands = [s for s in reconstructed_strands if all(b in "ACGT" for b in s)]

    if codec == "rs":
        decoded, decode_stats = rs_decode(reconstructed_strands, "rs", anchored)
    else:
        assert phys_bit_matrix is not None and ira_bit_matrix is not None
        decoded, decode_stats = decode_ldpc_coset_replay(
            reconstructed_strands,
            anchored,
            phys_bit_matrix=phys_bit_matrix,
            ira_bit_matrix=ira_bit_matrix,
            matrix_seed=matrix_seed,
            col_weight=args.col_weight,
            error_rate=args.ldpc_error_rate,
            max_iter=args.bp_max_iter,
            bp_method=args.bp_method,
            ms_scaling_factor=args.ms_scaling_factor,
            schedule=args.bp_schedule,
        )
    if args.algorithm == "bbs":
        decode_stats["bbs_invalid_output_erasures"] = invalid_bbs
    timings["decoding"] = time.monotonic() - stage_started

    targets = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in phys_refs] if anchored else phys_refs
    target_map = {s[:4]: s for s in targets}
    errors = [sum(a != b for a, b in zip(s[4:], target_map[s[:4]][4:])) for s in reconstructed_strands]
    bit_errs = 0
    total_bits = 0
    for s in reconstructed_strands:
        t = target_map[s[:4]]
        for a, b in zip(s[4:], t[4:]):
            total_bits += 2
            if a != b:
                ba, bb = BASE_TO_BITS[a], BASE_TO_BITS[b]
                bit_errs += (ba[0] != bb[0]) + (ba[1] != bb[1])

    original = INPUT_FILE.read_bytes()
    result = {
        "reads": n,
        "coverage": n / 255.0,
        "success": decoded == original,
        "decoded_sha256": hashlib.sha256(decoded).hexdigest() if decoded is not None else None,
        "expected_sha256": hashlib.sha256(original).hexdigest(),
        "clusters": stats,
        "index_assignment": assignment,
        "anchor_split_failures": split_failures,
        "decoder": decode_stats,
        "stage_seconds": timings,
        "elapsed_seconds": time.monotonic() - began,
        "reconstruction_evaluation": {
            "payload_base_errors_in_present_strands": sum(errors),
            "payload_bit_errors_in_present_strands": bit_errs,
            "present_strand_ber_pct": 100.0 * bit_errs / max(1, total_bits),
            "exact_present_strands": errors.count(0),
            "present_strands": len(errors),
            "missing_strands": 255 - len(errors),
        },
    }
    if reconstruction_stats is not None:
        result["reconstruction_engine"] = reconstruction_stats
    write_json(result_path, result)
    if not args.keep_artifacts:
        shutil.rmtree(work)
    print(
        f"real-{codec}-{args.dataset} {variant} reads={n} (cov={n/255:.1f}x) success={result['success']} "
        f"exact={errors.count(0)}/{len(errors)} ber={result['reconstruction_evaluation']['present_strand_ber_pct']:.2f}%",
        flush=True,
    )
    return result


def search(reads: list[str], callback, args: argparse.Namespace) -> dict:
    maximum = min(len(reads), args.max_reads)
    grid = list(range(args.min_reads, maximum + 1, args.step))
    if maximum >= args.min_reads and maximum not in grid:
        grid.append(maximum)
    observed: dict[int, dict] = {}
    for n in grid:
        observed[n] = callback(n)
        if args.search == "first-success" and observed[n]["success"]:
            break
    successes = [n for n, x in observed.items() if x["success"]]
    best = min(successes) if successes else None
    violations = [n for n, x in sorted(observed.items()) if not x["success"] and any(k < n for k in successes)]
    return {
        "smallest_successful_reads_tested": best,
        "coverage": best / 255.0 if best is not None else None,
        "status": "recovered" if best is not None else "no_success_on_tested_grid",
        "maximum_reads_tested": max(observed) if observed else 0,
        "search_read_cap": maximum,
        "search_policy": args.search,
        "tested_counts": sorted(observed),
        "failure_counts_above_a_success": violations,
        "exact_over_configured_range": args.step == 1,
        "success_by_reads": {str(n): x["success"] for n, x in sorted(observed.items())},
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--codec", choices=["rs", "ldpc"], required=True)
    p.add_argument("--dataset", choices=["original", "matched"], required=True)
    p.add_argument("--algorithm", choices=["bbs", "ensemble", "nwa"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--packaged-reads", type=Path, default=DEFAULT_PACKAGED_DIR)
    p.add_argument("--cache-root", type=Path, default=None, help="Optional full TSV cache dir (overrides --packaged-reads)")
    p.add_argument("--matched-root", type=Path, default=None, help="Optional full error-matching dir (overrides --packaged-reads)")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--base-seed", type=int, default=20261130)
    p.add_argument("--matrix-base-seed", type=int, default=42)
    p.add_argument("--col-weight", type=int, default=4)
    p.add_argument("--ldpc-error-rate", type=float, default=0.02)
    p.add_argument("--bp-method", choices=["product_sum", "minimum_sum"], default="product_sum")
    p.add_argument("--ms-scaling-factor", type=float, default=0.75)
    p.add_argument("--bp-schedule", choices=["serial", "parallel"], default="serial")
    p.add_argument("--bp-max-iter", type=int, default=100)
    p.add_argument("--min-reads", type=int, default=255)
    p.add_argument("--max-reads", type=int, default=20400)
    p.add_argument("--step", type=int, default=255)
    p.add_argument("--reads-per-cluster", type=int, default=100)
    p.add_argument("--search", choices=["first-success", "full-grid"], default="first-success")
    p.add_argument("--reconstruction-workers", type=int, default=8)
    p.add_argument("--trial-timeout", type=int, default=1800)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--keep-artifacts", action="store_true")
    args = p.parse_args(argv)

    args.output = args.output.expanduser().resolve()
    condition = f"real_{args.dataset}"

    if args.aggregate_only:
        from report_nn import aggregate

        print(json.dumps(aggregate(args.output), indent=2))
        return

    preflight_info = preflight(args.codec, args.matrix_base_seed, args.runs, args.col_weight)
    if args.prepare_only:
        print(json.dumps(preflight_info, indent=2))
        return

    original = INPUT_FILE.read_bytes()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in ("prepare_only", "aggregate_only")
        }
        plan.update(
            condition=condition,
            mode="real-coset-replay" if args.codec == "ldpc" else "real",
            pieces=1,
            python=sys.version,
            preflight=preflight_info,
        )
        if args.algorithm == "bbs":
            from bbs_adapter import provenance as bbs_provenance

            plan["bbs"] = bbs_provenance()
        frozen(args.output / "manifest.json", plan)

        phys_refs_map = {v: physical_references(args.codec, v) for v in VARIANTS}
        phys_mat_map: dict[str, np.ndarray | None] = {v: None for v in VARIANTS}
        if args.codec == "ldpc":
            for v in VARIANTS:
                anchored = v == "with-anchors"
                p_codec = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in phys_refs_map[v]] if anchored else phys_refs_map[v]
                phys_mat_map[v] = strands_to_bit_matrix(p_codec)

        for run in range(1, args.runs + 1):
            seed = args.base_seed + run * 1000 + 10
            mseed = args.matrix_base_seed + run - 1
            for variant in VARIANTS:
                folder = args.output / condition / f"run_{run:02d}" / "piece_01" / variant
                summary_path = folder / "summary.json"
                if summary_path.exists():
                    continue
                anchored = variant == "with-anchors"
                print(
                    f"\n=== {args.codec.upper()} {args.dataset}/{args.algorithm} | Run {run:02d}/{args.runs:02d} | {variant} | seed={seed} ===",
                    flush=True,
                )
                if args.dataset == "original" and args.cache_root is not None:
                    reads, meta = sample_real_original(args.cache_root, args.codec, variant, seed, args.max_reads)
                elif args.dataset == "matched" and args.matched_root is not None:
                    reads, meta = matched_sampling.sample(
                        args.matched_root, args.codec, variant, 1, 1, seed, args.max_reads
                    )
                else:
                    reads, meta = load_packaged_run(
                        args.packaged_reads, args.codec, args.dataset, variant, run, seed
                    )
                meta.update(
                    sample_seed=seed,
                    cluster_seed=seed + 2,
                    matrix_seed=mseed if args.codec == "ldpc" else None,
                    reads_sha256=hashlib.sha256(("\n".join(reads) + "\n").encode()).hexdigest(),
                )
                frozen(folder / "sample.json", meta)

                ira_mat = None
                if args.codec == "ldpc":
                    ira_refs = encode_strands(original, anchored, seed=mseed, col_weight=args.col_weight)
                    ira_codec = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in ira_refs] if anchored else ira_refs
                    ira_mat = strands_to_bit_matrix(ira_codec)

                def callback(n: int) -> dict:
                    try:
                        return trial(
                            reads,
                            n,
                            args.codec,
                            variant,
                            phys_refs_map[variant],
                            phys_mat_map[variant],
                            ira_mat,
                            mseed,
                            seed + 2,
                            folder / "trials",
                            args,
                        )
                    except Exception:
                        write_json(
                            folder / "trials" / f"reads_{n:06d}" / "error.json",
                            {"reads": n, "status": "software_error", "traceback": traceback.format_exc()},
                        )
                        raise

                outcome = search(reads, callback, args)
                outcome.update(condition=condition, run=run, piece=1, variant=variant, codec=args.codec)
                write_json(summary_path, outcome)
                print(
                    f"-> {args.codec.upper()} {args.dataset}/{args.algorithm} Run {run:02d} {variant}: "
                    f"status={outcome['status']} coverage={outcome['coverage']}",
                    flush=True,
                )

        from report_nn import aggregate

        final_report = aggregate(args.output)
        print(f"\n=== FINAL AGGREGATE ({args.output.name}) ===", flush=True)
        print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
