#!/usr/bin/env python3
"""Extract primer-bounded payloads from an ordered FASTQ stream.

The output for each assay is a TSV file containing:

    <1-based FASTQ record number>\t<oriented payload>

Rows preserve FASTQ order, which lets downstream experiments determine exactly
how many records from the top of the FASTQ were needed for recovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Iterator

import Levenshtein


LDPC_PRESET_ASSAYS = (
    "without-anchors:GTTGCGAACAAGCCGATGAT:GTAATACGCGACTTAAGCCG:176",
    "with-anchors:AGCTAACCTGCACCGATTGT:GGTATCTACCGCCTGAACAT:176",
    "with-inner-code:CTGCCAGTTAGATTCGGTCA:ACCAGCGATTCTTCATGACG:176",
)

_ASSAYS: tuple[dict[str, object], ...] = ()
_MAX_PRIMER_EDITS = 3
_LENGTH_TOLERANCE = 0.10


def reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def parse_assay(value: str) -> dict[str, object]:
    try:
        name, forward, reverse, payload_length = value.split(":")
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "assay must be NAME:FORWARD_PRIMER:REVERSE_PRIMER:PAYLOAD_LENGTH"
        ) from error
    forward = forward.upper()
    reverse = reverse.upper()
    if not name or any(base not in "ACGT" for base in forward + reverse):
        raise argparse.ArgumentTypeError("assay name and DNA primers must be valid")
    try:
        payload_length_int = int(payload_length)
    except ValueError as error:
        raise argparse.ArgumentTypeError("payload length must be an integer") from error
    if payload_length_int <= 0:
        raise argparse.ArgumentTypeError("payload length must be positive")
    return {
        "name": name,
        "forward": forward,
        "reverse": reverse,
        "reverse_forward": reverse_complement(forward),
        "reverse_reverse": reverse_complement(reverse),
        "payload_length": payload_length_int,
    }


def iter_fastq(path: Path, max_reads: int | None = None) -> Iterator[tuple[int, str]]:
    with path.open("r", encoding="ascii", errors="strict") as handle:
        read_number = 0
        while max_reads is None or read_number < max_reads:
            header = handle.readline()
            if not header:
                break
            sequence = handle.readline()
            separator = handle.readline()
            quality = handle.readline()
            if not sequence or not separator or not quality:
                raise ValueError(f"truncated FASTQ record after record {read_number}")
            read_number += 1
            if not header.startswith("@") or not separator.startswith("+"):
                raise ValueError(f"invalid FASTQ structure at record {read_number}")
            sequence = sequence.strip().upper()
            if len(sequence) != len(quality.rstrip("\r\n")):
                raise ValueError(
                    f"sequence/quality length mismatch at FASTQ record {read_number}"
                )
            yield read_number, sequence


def candidate_positions(
    sequence: str, primer: str, max_edits: int
) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    start = 0
    while True:
        position = sequence.find(primer, start)
        if position < 0:
            break
        positions.append((position, 0))
        start = position + 1
    if positions or max_edits == 0 or len(sequence) < len(primer):
        return positions

    primer_length = len(primer)
    for position in range(len(sequence) - primer_length + 1):
        distance = Levenshtein.distance(
            sequence[position : position + primer_length], primer
        )
        if distance <= max_edits:
            positions.append((position, distance))
    return positions


def extract_orientation(
    sequence: str,
    left_primer: str,
    right_primer: str,
    payload_length: int,
    reverse_payload: bool,
) -> tuple[tuple[int, int, int], str] | None:
    min_length = round(payload_length * (1.0 - _LENGTH_TOLERANCE))
    max_length = round(payload_length * (1.0 + _LENGTH_TOLERANCE))
    left_positions = candidate_positions(sequence, left_primer, _MAX_PRIMER_EDITS)
    right_positions = candidate_positions(sequence, right_primer, _MAX_PRIMER_EDITS)
    best: tuple[tuple[int, int, int], str] | None = None
    for left_position, left_distance in left_positions:
        payload_start = left_position + len(left_primer)
        for right_position, right_distance in right_positions:
            if right_position < payload_start:
                continue
            observed_length = right_position - payload_start
            if not min_length <= observed_length <= max_length:
                continue
            payload = sequence[payload_start:right_position]
            if reverse_payload:
                payload = reverse_complement(payload)
            score = (
                left_distance + right_distance,
                abs(observed_length - payload_length),
                left_position,
            )
            if best is None or score < best[0]:
                best = (score, payload)
    return best


def extract_assay(sequence: str, assay: dict[str, object]):
    payload_length = int(assay["payload_length"])
    direct = extract_orientation(
        sequence,
        str(assay["forward"]),
        str(assay["reverse"]),
        payload_length,
        False,
    )
    reverse = extract_orientation(
        sequence,
        str(assay["reverse_reverse"]),
        str(assay["reverse_forward"]),
        payload_length,
        True,
    )
    if direct is None:
        return reverse
    if reverse is None:
        return direct
    return min(direct, reverse, key=lambda match: match[0])


def initialize_worker(
    assays: tuple[dict[str, object], ...],
    max_primer_edits: int,
    length_tolerance: float,
) -> None:
    global _ASSAYS, _MAX_PRIMER_EDITS, _LENGTH_TOLERANCE
    _ASSAYS = assays
    _MAX_PRIMER_EDITS = max_primer_edits
    _LENGTH_TOLERANCE = length_tolerance


def process_read(item: tuple[int, str]):
    read_number, sequence = item
    if not sequence or "N" in sequence:
        return read_number, None, None, "invalid_sequence"

    matches = []
    for assay in _ASSAYS:
        match = extract_assay(sequence, assay)
        if match is not None:
            score, payload = match
            matches.append((score, str(assay["name"]), payload))
    if not matches:
        return read_number, None, None, "no_primer_pair"

    matches.sort(key=lambda match: match[0])
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        return read_number, None, None, "ambiguous_assay"
    _, assay_name, payload = matches[0]
    return read_number, assay_name, payload, "matched"


def source_metadata(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream an ordered FASTQ file, identify primer pairs approximately, "
            "orient payloads 5'->3', and write ordered payload indexes."
        )
    )
    parser.add_argument("reads_file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--preset",
        choices=["real-ldpc"],
        help="add the three LDPC real-dataset assays used by combined.fastq",
    )
    parser.add_argument(
        "--assay",
        action="append",
        type=parse_assay,
        default=[],
        help="NAME:FORWARD_PRIMER:REVERSE_PRIMER:PAYLOAD_LENGTH",
    )
    parser.add_argument("--max-primer-edits", type=int, default=3)
    parser.add_argument("--length-tolerance", type=float, default=0.10)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(32, cpu_count()),
        help="worker processes; use 1 for deterministic debugging",
    )
    parser.add_argument("--chunksize", type=int, default=500)
    parser.add_argument(
        "--max-reads",
        type=int,
        help="process only this many FASTQ records (useful for smoke tests)",
    )
    parser.add_argument("--progress-every", type=int, default=100000)
    args = parser.parse_args()
    if args.max_primer_edits < 0:
        parser.error("--max-primer-edits must be non-negative")
    if not 0 <= args.length_tolerance < 1:
        parser.error("--length-tolerance must be in [0, 1)")
    if args.workers < 1 or args.chunksize < 1:
        parser.error("--workers and --chunksize must be positive")
    if args.max_reads is not None and args.max_reads < 1:
        parser.error("--max-reads must be positive")
    assays = []
    if args.preset == "real-ldpc":
        assays.extend(parse_assay(spec) for spec in LDPC_PRESET_ASSAYS)
    assays.extend(args.assay)
    if not assays:
        parser.error("provide at least one --assay or use --preset real-ldpc")
    args.assay = assays
    names = [assay["name"] for assay in args.assay]
    if len(names) != len(set(names)):
        parser.error("assay names must be unique")
    return args


def main() -> int:
    args = parse_args()
    reads_file = args.reads_file.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    assays = tuple(args.assay)
    output_paths = {
        str(assay["name"]): output_dir / f"{assay['name']}.payloads.tsv"
        for assay in assays
    }
    output_handles = {
        name: path.open("w", encoding="ascii")
        for name, path in output_paths.items()
    }
    counts = Counter()
    started = time.monotonic()
    processed = 0

    iterator = iter_fastq(reads_file, args.max_reads)
    initialize_worker(assays, args.max_primer_edits, args.length_tolerance)
    if args.workers == 1:
        results = map(process_read, iterator)
        pool = None
    else:
        pool = Pool(
            processes=args.workers,
            initializer=initialize_worker,
            initargs=(assays, args.max_primer_edits, args.length_tolerance),
        )
        results = pool.imap(process_read, iterator, chunksize=args.chunksize)

    try:
        for read_number, assay_name, payload, status in results:
            processed = read_number
            counts[status] += 1
            if assay_name is not None:
                counts[f"matched:{assay_name}"] += 1
                output_handles[assay_name].write(f"{read_number}\t{payload}\n")
            if args.progress_every and read_number % args.progress_every == 0:
                elapsed = time.monotonic() - started
                print(
                    f"processed={read_number} records "
                    f"rate={read_number / max(elapsed, 1e-9):.1f} records/s "
                    + " ".join(
                        f"{name}={counts[f'matched:{name}']}"
                        for name in output_paths
                    ),
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        for handle in output_handles.values():
            handle.close()

    elapsed = time.monotonic() - started
    stats = {
        "complete": True,
        "extractor_sha256": sha256(Path(__file__).resolve()),
        "source": source_metadata(reads_file),
        "processed_fastq_records": processed,
        "max_reads": args.max_reads,
        "max_primer_edits": args.max_primer_edits,
        "length_tolerance": args.length_tolerance,
        "workers": args.workers,
        "assays": list(assays),
        "counts": dict(sorted(counts.items())),
        "outputs": {name: str(path) for name, path in output_paths.items()},
        "elapsed_seconds": elapsed,
    }
    (output_dir / "extraction_stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
