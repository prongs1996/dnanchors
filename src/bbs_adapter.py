"""Batched Bidirectional Beam Search (BBS) reconstruction with explicit erasure handling."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

from reconstruction import split_anchor

REPO_ROOT = Path(__file__).resolve().parents[1]
BBS_DIR = REPO_ROOT / "third_party/bbs"
BINARY = BBS_DIR / "target/release/bbs"
SETTINGS = {"k_min": 4, "k_max": 63, "beam_width": 20, "alpha": 1.0, "bidirectional": True}


def provenance() -> dict:
    if not BINARY.is_file():
        raise FileNotFoundError(
            f"BBS binary not built yet: {BINARY}. Run `./setup.sh` from the repository root."
        )
    return {
        "binary": str(BINARY),
        "binary_sha256": hashlib.sha256(BINARY.read_bytes()).hexdigest(),
        "settings": SETTINGS,
        "origin": json.loads((BBS_DIR / "source_origin.json").read_text(encoding="ascii")),
        "invalid_output_policy": (
            "after common index assignment, pass non-ACGT or wrong-length BBS consensuses "
            "as known erasures to the outer decoder; no algorithm fallback"
        ),
    }


def run_batch(clusters, length: int, work: Path, name: str, workers: int, timeout: int):
    if not clusters:
        return [], {"clusters": 0, "invalid_outputs": 0}
    if not BINARY.is_file():
        raise FileNotFoundError(
            f"BBS binary not built yet: {BINARY}. Run `./setup.sh` from the repository root."
        )
    input_path = work / f"{name}.input.txt"
    output_path = work / f"{name}.output.csv"
    with input_path.open("w", encoding="ascii") as f:
        f.write(f"{len(clusters)}\n")
        for cluster in clusters:
            f.write(f"{len(cluster)}\n")
            for read in cluster:
                f.write(f"{read},I\n")
    command = [
        str(BINARY),
        str(input_path),
        "--format",
        "dna_storage_toolkit",
        "-l",
        str(length),
        "-t",
        str(workers),
        "-k",
        "4",
        "-K",
        "63",
        "-b",
        "20",
        "-a",
        "1",
        "-o",
        str(output_path),
    ]
    with (work / f"{name}.log").open("w", encoding="ascii") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    with output_path.open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(clusters) or [int(r["read_id"]) for r in rows] != list(
        range(1, len(clusters) + 1)
    ):
        raise ValueError("BBS output cluster ordering/count mismatch")
    raw = [r["reconstruction_result"].strip() for r in rows]
    valid = [len(s) == length and all(b in "ACGT" for b in s) for s in raw]
    sequences = [s if ok else "N" * length for s, ok in zip(raw, valid)]
    return sequences, {
        "clusters": len(clusters),
        "invalid_outputs": valid.count(False),
        "raw_output_lengths": sorted(set(map(len, raw))),
        "selected_k_min": min(int(r["k"]) for r in rows),
        "selected_k_max": max(int(r["k"]) for r in rows),
        "command": command,
    }


def reconstruct(clusters, anchored: bool, workers: int, timeout: int, work: Path):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if not anchored:
        strands, stats = run_batch(clusters, 176, work, "whole", workers, timeout)
        return strands, 0, {"engine": "bbs", "whole": stats}
    jobs = []
    positions = []
    strands = ["A" * 168 for _ in clusters]
    split_failures = 0
    for index, cluster in enumerate(clusters):
        splits = [s for read in cluster if (s := split_anchor(read)) is not None]
        if not splits:
            split_failures += 1
            continue
        positions.append(index)
        jobs.extend([[s[0] for s in splits], [s[1] for s in splits]])
    halves, stats = run_batch(jobs, 84, work, "halves", workers, timeout)
    for j, index in enumerate(positions):
        strands[index] = halves[2 * j] + halves[2 * j + 1]
    return strands, split_failures, {
        "engine": "bbs",
        "halves": stats,
        "clusters_without_anchor_split": split_failures,
    }
