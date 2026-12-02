#!/usr/bin/env python3
"""Self-contained clustering, cluster-selection, prefix-assignment, and trace-reconstruction helpers."""
from __future__ import annotations

import configparser
import hashlib
import heapq
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = REPO_ROOT / "third_party"
CLUSTER_DIR = THIRD_PARTY / "clustering"
CLUSTER_INCLUDE = CLUSTER_DIR / "includes"
CLUSTER_CONFIG = CLUSTER_DIR / "clustering_config.cfg"
CLUSTER_SOURCES = [
    CLUSTER_DIR / "src/parallel_clustering.cpp",
    CLUSTER_DIR / "src/configparser.cpp",
    CLUSTER_DIR / "src/_editdistance.cpp",
]
CLUSTER_HEADERS = [
    CLUSTER_INCLUDE / "configparser.h",
    CLUSTER_INCLUDE / "_editdistance.h",
]
CLUSTER_BINARY = REPO_ROOT / "build/parallel_clustering"

_RECON_MODULE = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_clustering_binary() -> Path:
    """Compile the deterministic C++ Levenshtein/LSH clustering engine if needed."""
    inputs = CLUSTER_SOURCES + CLUSTER_HEADERS
    if CLUSTER_BINARY.exists() and CLUSTER_BINARY.stat().st_mtime >= max(
        p.stat().st_mtime for p in inputs
    ):
        return CLUSTER_BINARY

    CLUSTER_BINARY.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "g++",
        "-O3",
        f"-I{CLUSTER_INCLUDE}",
        *(str(p) for p in CLUSTER_SOURCES),
        "-o",
        str(CLUSTER_BINARY),
        "-lpthread",
    ]
    print("Building C++ Levenshtein clustering binary ->", CLUSTER_BINARY, flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return CLUSTER_BINARY


def make_cluster_config(
    destination: Path,
    *,
    profile: str = "nanopore",
    expected_strands: int = 255,
    strand_length: int = 176,
    hash_minus_anchor: int = 4,
    cluster_size: int = 5000,
) -> None:
    """Write a clustering_config.cfg calibrated for 176-nt nanopore payloads."""
    config = configparser.ConfigParser()
    config.read(CLUSTER_CONFIG)
    locations = config["file_locations"]
    locations["input_pool"] = "NoisyStrands.txt"
    locations["underlying_clusters"] = "unused.txt"
    locations["debug_info"] = "debug.txt"
    locations["output_clusters"] = "ClusteredStrands.txt"
    locations["cleaned_up_clusters"] = "kickwrong.txt"
    locations["recycled_clusters"] = "recycle.txt"
    config["flags"]["info_uc"] = "0"
    config["flags"]["auto_tuning"] = "0"

    if profile in ("nanopore", "nn-long"):
        config["parameters"].update(
            {
                "num_underlying_strands": str(expected_strands),
                "cluster_size": str(cluster_size),
                "strand_length": str(strand_length),
                "theta_low": "9",
                "theta_high": "127",
                "hash_minus_anchor_length": str(hash_minus_anchor),
                "cluster_diameter": "44",
                "num_global_iter": "500",
            }
        )
    elif profile != "default":
        raise ValueError(f"Unknown cluster profile: {profile}")

    with destination.open("w", encoding="utf-8") as handle:
        config.write(handle)


def select_largest_clusters(
    input_path: Path,
    output_path: Path,
    index_votes_path: Path,
    expected_clusters: int,
    reads_per_cluster: int,
) -> dict[str, Any]:
    """Retain the largest <= expected_clusters families and evenly cap reads per cluster."""
    heap: list[tuple[int, int, list[str], Counter[str]]] = []
    total_clusters = 0
    total_reads = 0
    with input_path.open("r", encoding="ascii") as source:
        first_line = source.readline()
        if not first_line:
            raise ValueError(f"Empty clustered file: {input_path}")
        declared_clusters = int(first_line.strip())

        for cluster_index in range(declared_clusters):
            size_line = source.readline()
            if not size_line:
                raise ValueError(f"{input_path} ended before cluster {cluster_index}")
            cluster_size = int(size_line.strip())
            retained_reads: list[str] = []
            retained_count = min(cluster_size, reads_per_cluster)
            if retained_count <= 1:
                retained_indices = {0} if retained_count else set()
            else:
                retained_indices = {
                    idx * (cluster_size - 1) // (retained_count - 1)
                    for idx in range(retained_count)
                }
            prefix_counts: Counter[str] = Counter()
            for read_index in range(cluster_size):
                read = source.readline()
                if not read:
                    raise ValueError(f"{input_path} ended inside cluster {cluster_index}")
                seq = read.strip()
                if len(seq) >= 4:
                    prefix_counts[seq[:4]] += 1
                if read_index in retained_indices:
                    retained_reads.append(seq)
            total_clusters += 1
            total_reads += cluster_size
            candidate = (cluster_size, cluster_index, retained_reads, prefix_counts)
            if len(heap) < expected_clusters:
                heapq.heappush(heap, candidate)
            elif candidate[:2] > heap[0][:2]:
                heapq.heapreplace(heap, candidate)
        if source.readline():
            raise ValueError(f"{input_path} has trailing data after its clusters")

    selected = sorted(heap, key=lambda c: c[1])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="ascii") as out:
        out.write(f"{len(selected)}\n")
        for _, _, reads, _ in selected:
            out.write(f"{len(reads)}\n")
            for r in reads:
                out.write(r + "\n")

    index_votes_path.write_text(
        json.dumps(
            [
                {
                    "cluster_index": cluster_index,
                    "cluster_size": cluster_size,
                    "prefix_counts": dict(prefix_counts),
                }
                for cluster_size, cluster_index, _, prefix_counts in selected
            ],
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )

    sizes = sorted(c[0] for c in selected)
    return {
        "raw_clusters": total_clusters,
        "raw_clustered_reads": total_reads,
        "selected_clusters": len(selected),
        "selected_original_reads": sum(sizes),
        "selected_written_reads": sum(min(s, reads_per_cluster) for s in sizes),
        "sampling": "evenly-spaced-across-cluster",
        "reads_per_cluster_cap": reads_per_cluster,
        "smallest_selected_cluster": sizes[0] if sizes else 0,
        "median_selected_cluster": sizes[len(sizes) // 2] if sizes else 0,
        "largest_selected_cluster": sizes[-1] if sizes else 0,
    }


def read_clustered_clusters(input_path: Path) -> list[list[str]]:
    clusters: list[list[str]] = []
    with input_path.open("r", encoding="ascii") as source:
        first_line = source.readline()
        if not first_line:
            raise ValueError(f"Empty clustered file: {input_path}")
        declared_clusters = int(first_line.strip())
        for cluster_index in range(declared_clusters):
            size_line = source.readline()
            if not size_line:
                raise ValueError(f"{input_path} ended before cluster {cluster_index}")
            cluster_size = int(size_line.strip())
            cluster = []
            for _ in range(cluster_size):
                read = source.readline()
                if not read:
                    raise ValueError(f"{input_path} ended inside cluster {cluster_index}")
                cluster.append(read.strip())
            clusters.append(cluster)
        if source.readline():
            raise ValueError(f"{input_path} has trailing data after its clusters")
    return clusters


def minimum_cost_assignment(costs: list[list[int]]) -> list[int]:
    """Exact Hungarian algorithm for rectangular minimum-cost assignment."""
    if not costs:
        return []
    row_count = len(costs)
    col_count = len(costs[0])
    if row_count > col_count:
        raise ValueError("Assignment has more rows than columns")
    infinity = 10**18
    u = [0] * (row_count + 1)
    v = [0] * (col_count + 1)
    p = [0] * (col_count + 1)
    way = [0] * (col_count + 1)
    for row in range(1, row_count + 1):
        p[0] = row
        j0 = 0
        minv = [infinity] * (col_count + 1)
        used = [False] * (col_count + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = infinity
            j1 = 0
            for j in range(1, col_count + 1):
                if used[j]:
                    continue
                cur = costs[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(col_count + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * row_count
    for j in range(1, col_count + 1):
        if p[j]:
            assignment[p[j] - 1] = j - 1
    return assignment


def reassign_reconstructed_prefixes(
    reconstructed_path: Path,
    index_votes_path: Path,
    target_prefixes: list[str],
) -> dict[str, int]:
    """Assign reconstructed clusters to the 255 strand indices via raw-read prefix votes."""
    strands = [
        ln.strip()
        for ln in reconstructed_path.read_text(encoding="ascii").splitlines()
        if ln.strip()
    ]
    votes = json.loads(index_votes_path.read_text(encoding="ascii"))
    if len(strands) != len(votes):
        raise ValueError(f"Reconstructed {len(strands)} clusters vs. {len(votes)} vote records")
    costs = [
        [-int(rec["prefix_counts"].get(prefix, 0)) for prefix in target_prefixes]
        for rec in votes
    ]
    assignment = minimum_cost_assignment(costs)
    corrected = []
    changed = 0
    assigned_votes = 0
    for strand, rec, target_idx in zip(strands, votes, assignment):
        prefix = target_prefixes[target_idx]
        changed += strand[:4] != prefix
        assigned_votes += int(rec["prefix_counts"].get(prefix, 0))
        corrected.append(prefix + strand[4:])
    reconstructed_path.write_text("\n".join(corrected) + "\n", encoding="ascii")
    return {
        "assigned_clusters": len(corrected),
        "reassigned_prefixes": changed,
        "assigned_raw_prefix_votes": assigned_votes,
    }


def normalize_length(sequence: str, length: int) -> str:
    if len(sequence) >= length:
        return sequence[:length]
    pad = sequence[-1] if sequence else "A"
    return sequence + pad * (length - len(sequence))


def load_recon_module():
    global _RECON_MODULE
    if _RECON_MODULE is None:
        recon_dir = str((THIRD_PARTY / "reconstruction").resolve())
        if recon_dir not in sys.path:
            sys.path.insert(0, recon_dir)
        import recon  # type: ignore

        _RECON_MODULE = recon
    return _RECON_MODULE


def reconstruct_sequence(reads: list[str], length: int, algorithm: int) -> str:
    """Reconstruct a single strand segment: 0=DBMA, 1=BMA, 2=POA/NWA."""
    if not reads:
        raise ValueError("Cannot reconstruct an empty cluster")
    mod = load_recon_module()
    if algorithm == 0:
        forward = mod.recover_strand(list(reads), length)
        reverse = mod.recover_strand([r[::-1] for r in reads], length)[::-1]
        split = max(0, length // 2 - 1)
        return normalize_length(forward[:split] + reverse[split:length], length)
    if algorithm == 1:
        return normalize_length(mod.recover_strand(list(reads), length), length)
    if algorithm == 2:
        return normalize_length(mod.NW_recover_strand(list(reads), length), length)
    raise ValueError(f"Unknown reconstruction algorithm: {algorithm}")
