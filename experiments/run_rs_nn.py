#!/usr/bin/env python3
"""End-to-end paired Reed-Solomon experiments using Seq2seqRNN-176 (Fig. 5a, Table 2, Table S6)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from codec import INDEXES, decode
from nn_simulator import DEFAULT_MODEL_DIR, DEFAULT_NN_DIR, generate_noisy_pool, sha256_file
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
REF_FILES = {
    "without-anchors": REPO_ROOT / "data/references/rs_without_anchors_216nt.txt",
    "with-anchors": REPO_ROOT / "data/references/rs_with_anchors_216nt.txt",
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


def rs_references(variant: str) -> list[str]:
    anchored = variant == "with-anchors"
    lines = REF_FILES[variant].read_text(encoding="ascii").splitlines()
    payloads = [s.strip()[20:-20] for s in lines if s.strip()]
    assert len(payloads) == 255 and {len(s) for s in payloads} == {176}
    if anchored:
        assert all(s[84:92] == "CTCTGGAA" for s in payloads)
    return payloads


def preflight() -> dict:
    original = INPUT_FILE.read_bytes()
    assert len(original) == 8815
    results = {}
    for variant in VARIANTS:
        anchored = variant == "with-anchors"
        p = rs_references(variant)
        strands = [s[:84] + s[92:] for s in p] if anchored else p
        decoded, stats = decode(strands, "rs", anchored)
        assert decoded == original, (variant, stats)
        results[f"rs/{variant}"] = {"clean_decode": True, "sha256": hashlib.sha256(decoded).hexdigest()}
    build_dir = CLUSTER_BINARY.parent
    build_dir.mkdir(parents=True, exist_ok=True)
    with (build_dir / ".build.lock").open("w") as build_lock:
        fcntl.flock(build_lock, fcntl.LOCK_EX)
        build_clustering_binary()
    results["cluster_binary"] = str(CLUSTER_BINARY)
    return results


def trial(reads: list[str], n: int, variant: str, seed: int, folder: Path, args: argparse.Namespace) -> dict:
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
    make_cluster_config(work / "clustering_config.cfg", profile=args.cluster_profile)

    env = os.environ.copy()
    env.update(DNANCHORS_CLUSTER_SEED=str(seed), DNANCHORS_CLUSTER_THREADS="1")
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
    decoded, decode_stats = decode(reconstructed_strands, "rs", anchored)
    if args.algorithm == "bbs":
        decode_stats["bbs_invalid_output_erasures"] = invalid_bbs
    timings["decoding"] = time.monotonic() - stage_started

    targets = rs_references(variant)
    if anchored:
        targets = [s[:84] + s[92:] for s in targets]
    target_map = {s[:4]: s for s in targets}
    errors = [sum(a != b for a, b in zip(s[4:], target_map[s[:4]][4:])) for s in reconstructed_strands]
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
        f"rs {variant} reads={n} (cov={n/255:.1f}x) success={result['success']} "
        f"exact={errors.count(0)}/{len(errors)} errs={sum(errors)} "
        f"clusters={stats['raw_clusters']}->{stats['selected_clusters']}",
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
    p.add_argument("--output", type=Path, required=True, help="Output directory (e.g. outputs/rs_nn_bbs)")
    p.add_argument("--nn-dir", type=Path, default=DEFAULT_NN_DIR)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--condition", default="ms_nano_176_rnn")
    p.add_argument("--algorithm", choices=["dbma", "nwa", "ensemble", "bbs"], default="bbs")
    p.add_argument("--cluster-profile", choices=["nanopore", "default"], default="nanopore")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--base-seed", type=int, default=20261130)
    p.add_argument("--source-coverage", type=int, default=100)
    p.add_argument("--min-reads", type=int, default=255)
    p.add_argument("--max-reads", type=int, default=20400)
    p.add_argument("--step", type=int, default=255)
    p.add_argument("--reads-per-cluster", type=int, default=100)
    p.add_argument("--search", choices=["first-success", "full-grid"], default="first-success")
    p.add_argument("--device", default="cuda")
    p.add_argument("--min-len", type=int, default=140)
    p.add_argument("--max-len", type=int, default=212)
    p.add_argument("--reconstruction-workers", type=int, default=8)
    p.add_argument("--trial-timeout", type=int, default=1800)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--keep-artifacts", action="store_true")
    args = p.parse_args(argv)

    args.output = args.output.expanduser().resolve()
    args.nn_dir = args.nn_dir.expanduser().resolve()
    args.model_dir = args.model_dir.expanduser().resolve()

    if args.aggregate_only:
        from report_nn import aggregate

        print(json.dumps(aggregate(args.output), indent=2))
        return

    if args.prepare_only:
        rep = preflight()
        rep["checkpoint_sha256"] = sha256_file(args.model_dir / "checkpoint.pth")
        print(json.dumps(rep, indent=2))
        return

    if args.source_coverage * 255 < args.max_reads:
        p.error("source-coverage must supply at least max-reads")

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight_info = preflight()
        plan = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in ("prepare_only", "aggregate_only")
        }
        plan.update(
            codec="rs",
            mode="nn-simulation",
            pieces=1,
            checkpoint_sha256=sha256_file(args.model_dir / "checkpoint.pth"),
            python=sys.version,
            preflight=preflight_info,
        )
        if args.algorithm == "bbs":
            from bbs_adapter import provenance as bbs_provenance

            plan["bbs"] = bbs_provenance()
        frozen(args.output / "manifest.json", plan)

        for run in range(1, args.runs + 1):
            seed = args.base_seed + run * 1000 + 10
            for variant in VARIANTS:
                folder = args.output / args.condition / f"run_{run:02d}" / "piece_01" / variant
                summary_path = folder / "summary.json"
                if summary_path.exists():
                    continue
                print(f"\n=== RS {args.algorithm} | Run {run:02d}/{args.runs:02d} | {variant} | seed={seed} ===", flush=True)
                t_gen = time.monotonic()
                refs = rs_references(variant)
                reads, meta = generate_noisy_pool(
                    refs,
                    coverage=args.source_coverage,
                    noise_seed=seed,
                    shuffle_seed=seed + 1,
                    nn_dir=args.nn_dir,
                    model_dir=args.model_dir,
                    device=args.device,
                    min_len=args.min_len,
                    max_len=args.max_len,
                )
                reads = reads[: args.max_reads]
                gen_sec = time.monotonic() - t_gen
                meta.update(
                    sample_seed=seed,
                    cluster_seed=seed + 2,
                    generation_seconds=gen_sec,
                    reads_sha256=hashlib.sha256(("\n".join(reads) + "\n").encode()).hexdigest(),
                )
                frozen(folder / "sample.json", meta)

                def callback(n: int) -> dict:
                    try:
                        return trial(reads, n, variant, seed + 2, folder / "trials", args)
                    except Exception:
                        write_json(
                            folder / "trials" / f"reads_{n:06d}" / "error.json",
                            {"reads": n, "status": "software_error", "traceback": traceback.format_exc()},
                        )
                        raise

                outcome = search(reads, callback, args)
                outcome.update(condition=args.condition, run=run, piece=1, variant=variant, codec="rs")
                write_json(summary_path, outcome)
                print(f"-> Run {run:02d} {variant}: status={outcome['status']} coverage={outcome['coverage']}", flush=True)

        from report_nn import aggregate

        final_report = aggregate(args.output)
        print("\n=== FINAL AGGREGATE ===", flush=True)
        print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
