#!/usr/bin/env python3
"""Cluster-level benchmarks: positional error (Fig. 2), anchor design sweeps (Fig. 3),
cross-dataset accuracy/runtime (Table 1), and 1x8 nt vs 2x4 nt ablation (Table S5).

Uses packaged wet-lab RS clusters (data/wetlab_reads/rs_positional_clusters_3draws.json.gz)
and Seq2seqRNN-176 out of the box. Optionally pass --ms-dir, --chandak-dir, and
--dnaformer-file to include the three third-party published nanopore datasets.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import Levenshtein
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import bbs_adapter
import nn_simulator
from pipeline_utils import load_recon_module

BASES = "ACGT"
PACKAGED_CLUSTERS = REPO_ROOT / "data/wetlab_reads/rs_positional_clusters_3draws.json.gz"


@torch.no_grad()
def nn_sample_clusters(clean_strands: list[str], reads_per_strand: int, seed: int, device: str = "cuda") -> list[list[str]]:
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
    all_clusters: list[list[str]] = []
    batch_size = 255
    for start in range(0, len(clean_strands), batch_size):
        batch = clean_strands[start : start + batch_size]
        max_in = max(len(s) for s in batch) + 2
        toks = [[1] + [encode[c] for c in s] + [2] + [0] * (max_in - len(s) - 2) for s in batch]
        enc_inp = torch.tensor(toks, dtype=torch.long, device=dev)
        enc_out, _ = model.encoder(enc_inp)
        B = enc_out.shape[0]
        enc_len = torch.tensor([enc_out.shape[1]], dtype=torch.long, device=dev)
        chunk_cov = max(1, min(reads_per_strand, 1024 // max(1, B)))
        per_strand: list[list[str]] = [[] for _ in range(B)]
        done = 0
        while done < reads_per_strand:
            cur = min(chunk_cov, reads_per_strand - done)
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
        all_clusters.extend(per_strand)
    return all_clusters


def norm_len(seq: str, target_len: int) -> str:
    return seq[:target_len] if len(seq) >= target_len else seq + "A" * (target_len - len(seq))


def bma_single(reads: list[str], target_len: int) -> str:
    mod = load_recon_module()
    return "A" * target_len if not reads else norm_len(mod.recover_strand(list(reads), target_len), target_len)


def dbma_single(reads: list[str], target_len: int) -> str:
    mod = load_recon_module()
    if not reads:
        return "A" * target_len
    fwd = mod.recover_strand(list(reads), target_len)
    rev = mod.recover_strand([r[::-1] for r in reads], target_len)[::-1]
    half = target_len // 2
    return norm_len(fwd[:half] + rev[half:], target_len)


def poa_single(reads: list[str], target_len: int) -> str:
    mod = load_recon_module()
    return "A" * target_len if not reads else norm_len(mod.NW_recover_strand(list(reads), target_len), target_len)


def ensemble_single(reads: list[str], target_len: int) -> str:
    c_d = dbma_single(reads, target_len)
    c_p = poa_single(reads, target_len)
    return c_d if sum(Levenshtein.distance(c_d, r) for r in reads) <= sum(Levenshtein.distance(c_p, r) for r in reads) else c_p


def split_read_general(read: str, anchor: str, position: int, window: int, max_edits: int):
    alen = len(anchor)
    start_min = max(0, position - window)
    start_max = min(len(read), position + window)
    hits = []
    pos = read.find(anchor, start_min)
    while 0 <= pos <= start_max:
        hits.append(pos)
        pos = read.find(anchor, pos + 1)
    if hits:
        s = min(hits, key=lambda x: (abs(x - position), x))
        return read[:s], read[s + alen :], s, 0
    if max_edits <= 0:
        return None
    best = chosen = None
    l_min, l_max = max(1, alen - max_edits), alen + max_edits
    center = position + alen / 2.0
    for s in range(start_min, start_max + 1):
        for ln in range(l_min, l_max + 1):
            e = s + ln
            if e > len(read):
                continue
            dist = Levenshtein.distance(read[s:e], anchor, score_cutoff=max_edits)
            if dist > max_edits:
                continue
            score = (dist, abs(s + ln / 2.0 - center), abs(ln - alen), s)
            if best is None or score < best:
                best = score
                chosen = (s, e, dist)
    if chosen is None:
        return None
    s, e, dist = chosen
    return read[:s], read[e:], s, dist


def inspect_anchor_window(read: str, anchor: str, position: int, window: int) -> tuple[int, int]:
    alen = len(anchor)
    start_min = max(0, position - window)
    start_max = min(len(read) - alen, position + window)
    if start_max < start_min:
        return alen, 0
    best_d = alen + 1
    best_starts: set[int] = set()
    for s in range(start_min, start_max + 1):
        d_here = alen + 1
        for dl in (-1, 0, 1):
            ln = alen + dl
            if ln < 1 or s + ln > len(read):
                continue
            d = Levenshtein.distance(read[s : s + ln], anchor)
            if d < d_here:
                d_here = d
        if d_here < best_d:
            best_d = d_here
            best_starts = {s}
        elif d_here == best_d:
            best_starts.add(s)
    return best_d, len(best_starts)


def reconstruct_anchored_single(reads: list[str], anchor: str, left_len: int, right_len: int, window: int, max_edits: int, algo: str) -> str:
    splits = [x for r in reads if (x := split_read_general(r, anchor, left_len, window, max_edits)) is not None]
    fn_map = {"bma": bma_single, "dbma": dbma_single, "poa": poa_single, "ensemble": ensemble_single}
    if not splits:
        full_len = left_len + len(anchor) + right_len
        c = fn_map[algo](reads, full_len)
        return c[:left_len] + anchor + c[left_len + len(anchor) :]
    lefts, rights = [x[0] for x in splits], [x[1] for x in splits]
    if algo == "ensemble":
        c_d = dbma_single(lefts, left_len) + anchor + dbma_single(rights, right_len)
        c_p = poa_single(lefts, left_len) + anchor + poa_single(rights, right_len)
        return c_d if sum(Levenshtein.distance(c_d, r) for r in reads) <= sum(Levenshtein.distance(c_p, r) for r in reads) else c_p
    fn = fn_map[algo]
    return fn(lefts, left_len) + anchor + fn(rights, right_len)


def reconstruct_anchored_bbs_batch(clusters, anchors, left_len, right_len, window, max_edits, work, name, threads=1):
    t0 = time.perf_counter()
    left_jobs, right_jobs, valid_idxs = [], [], []
    out = ["N" * (left_len + len(anchors[i]) + right_len) for i in range(len(clusters))]
    for i, (reads, anc) in enumerate(zip(clusters, anchors)):
        splits = [x for r in reads if (x := split_read_general(r, anc, left_len, window, max_edits)) is not None]
        if not splits:
            continue
        valid_idxs.append(i)
        left_jobs.append([x[0] for x in splits])
        right_jobs.append([x[1] for x in splits])
    if left_len == right_len:
        interleaved = [job for pair in zip(left_jobs, right_jobs) for job in pair]
        halves, _ = bbs_adapter.run_batch(interleaved, left_len, work, f"{name}_halves", workers=threads, timeout=600)
        for j, idx in enumerate(valid_idxs):
            l_s, r_s = halves[2 * j], halves[2 * j + 1]
            out[idx] = "N" * len(out[idx]) if ("N" in l_s or "N" in r_s) else l_s + anchors[idx] + r_s
    else:
        l_seqs, _ = bbs_adapter.run_batch(left_jobs, left_len, work, f"{name}_left", workers=threads, timeout=600)
        r_seqs, _ = bbs_adapter.run_batch(right_jobs, right_len, work, f"{name}_right", workers=threads, timeout=600)
        for j, idx in enumerate(valid_idxs):
            out[idx] = "N" * len(out[idx]) if ("N" in l_seqs[j] or "N" in r_seqs[j]) else l_seqs[j] + anchors[idx] + r_seqs[j]
    return out, time.perf_counter() - t0


def eval_predictions(preds: list[str], refs: list[str], anchor_slice: tuple[int, int] | None = None) -> dict:
    L = len(refs[0])
    pos_counts = np.zeros(L, dtype=np.int64)
    pos_errs = np.zeros(L, dtype=np.int64)
    eds, non_anc_eds = [], []
    exact = invalid = 0
    for p, r in zip(preds, refs):
        if "N" in p:
            invalid += 1
            eds.append(L)
            if anchor_slice:
                non_anc_eds.append(L - (anchor_slice[1] - anchor_slice[0]))
            pos_counts += 1
            pos_errs += 1
            continue
        eds.append(Levenshtein.distance(p, r))
        if p == r:
            exact += 1
        if anchor_slice:
            a0, a1 = anchor_slice
            non_anc_eds.append(Levenshtein.distance(p[:a0] + p[a1:], r[:a0] + r[a1:]))
        p_norm = norm_len(p, L)
        for idx in range(L):
            pos_counts[idx] += 1
            if p_norm[idx] != r[idx]:
                pos_errs[idx] += 1
    mask = np.ones(L, dtype=bool)
    if anchor_slice:
        mask[anchor_slice[0] : anchor_slice[1]] = False
    hamming_acc = 100.0 * (1.0 - float(pos_errs[mask].sum()) / float(pos_counts[mask].sum()))
    non_anc_acc = (
        100.0 * (1.0 - sum(non_anc_eds) / (len(refs) * (L - (anchor_slice[1] - anchor_slice[0]))))
        if anchor_slice
        else 100.0 * (1.0 - sum(eds) / (len(refs) * L))
    )
    return {
        "n_clusters": len(refs),
        "strand_len": L,
        "non_anchor_base_acc_pct": round(non_anc_acc, 4),
        "non_anchor_hamming_acc_pct": round(hamming_acc, 4),
        "exact_strand_pct": round(100.0 * exact / len(refs), 4),
        "invalid_erasure_pct": round(100.0 * invalid / len(refs), 4),
        "per_pos_err_rate": [round(float(e / c), 5) for e, c in zip(pos_errs, pos_counts)],
    }


def load_paired_centers_clusters(centers_path: Path, clusters_path: Path, max_clusters: int, min_reads: int, cov: int, seed: int):
    rng = random.Random(seed)
    centers = [ln.strip() for ln in centers_path.read_text(encoding="ascii").splitlines() if ln.strip()]
    clusters, cur = [], []
    with clusters_path.open(encoding="ascii") as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("=="):
                if cur or clusters:
                    clusters.append(cur)
                cur = []
            elif s:
                cur.append(s)
    if cur:
        clusters.append(cur)
    if len(clusters) == len(centers) + 1 and not clusters[0]:
        clusters = clusters[1:]
    eligible = [i for i, cl in enumerate(clusters) if len(cl) >= min_reads and len(centers[i]) == len(centers[0])]
    rng.shuffle(eligible)
    chosen = eligible[:max_clusters]
    return [centers[i] for i in chosen], [rng.sample(clusters[i], cov) for i in chosen]


def load_dnaformer_binned(path: Path, max_clusters: int, min_reads: int, cov: int, seed: int):
    rng = random.Random(seed)
    refs, cls = [], []
    cur_ref, cur_reads = None, []
    with path.open(encoding="ascii") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                if cur_ref is not None and len(cur_reads) >= min_reads:
                    refs.append(cur_ref)
                    cls.append(cur_reads)
                cur_ref, cur_reads = None, []
                continue
            if s.startswith("*"):
                continue
            if cur_ref is None:
                cur_ref = s
            else:
                cur_reads.append(s)
            if len(refs) >= max_clusters * 4:
                break
    if cur_ref is not None and len(cur_reads) >= min_reads:
        refs.append(cur_ref)
        cls.append(cur_reads)
    modal_len = max(set(len(r) for r in refs), key=lambda x: sum(1 for r in refs if len(r) == x))
    idx = [i for i, r in enumerate(refs) if len(r) == modal_len]
    rng.shuffle(idx)
    idx = idx[:max_clusters]
    return [refs[i] for i in idx], [rng.sample(cls[i], cov) for i in idx]


def make_prefix_suffix_disjoint_anchor(alen: int) -> str:
    if alen == 0:
        return ""
    half = alen // 2
    return "".join("AC"[i % 2] for i in range(half)) + "".join("GT"[i % 2] for i in range(alen - half))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/benchmarks")
    p.add_argument("--ms-dir", type=Path, default=None, help="Directory with Microsoft Centers.txt & Clusters.txt")
    p.add_argument("--chandak-dir", type=Path, default=None, help="Directory with Centers_chandak.txt & Clusters_chandak.txt")
    p.add_argument("--dnaformer-file", type=Path, default=None, help="Path to BinnedNanoporeFirstFlowcell.txt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-bbs", action="store_true", help="Skip Rust BBS if cargo/BBS binary is not built")
    args = p.parse_args()

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    use_bbs = (not args.skip_bbs) and bbs_adapter.BINARY.is_file()

    print(f"Loading packaged wet-lab RS clusters from {PACKAGED_CLUSTERS}...")
    with gzip.open(PACKAGED_CLUSTERS, "rt", encoding="ascii") as f:
        pkg = json.load(f)
    rs_wo_refs = pkg["without_anchors"]["refs"]
    rs_wi_refs = pkg["with_anchors"]["refs"]
    rs_wo_draws = pkg["without_anchors"]["draws"]  # 3 draws x 255 x 10
    rs_wi_draws = pkg["with_anchors"]["draws"]
    rs_wo_cls = rs_wo_draws[0]
    rs_wi_cls = rs_wi_draws[0]

    nn_wo_cls = nn_sample_clusters(rs_wo_refs, reads_per_strand=10, seed=42, device=args.device)
    nn_wi_cls = nn_sample_clusters(rs_wi_refs, reads_per_strand=10, seed=42, device=args.device)

    # 1. Positional error analysis (Fig. 2)
    print("\n=== Experiment A: Positional Error Profiles ===")
    exp_a: dict = {"real_rs_176": {}}
    wo_refs_3 = rs_wo_refs * 3
    wi_refs_3 = rs_wi_refs * 3
    wo_cls_3 = [cl for draw in rs_wo_draws for cl in draw]
    wi_cls_3 = [cl for draw in rs_wi_draws for cl in draw]
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td)
        for algo in ["dbma", "poa", "ensemble"]:
            fn = {"dbma": dbma_single, "poa": poa_single, "ensemble": ensemble_single}[algo]
            exp_a["real_rs_176"][f"{algo}_without"] = eval_predictions([fn(cl, 176) for cl in wo_cls_3], wo_refs_3, (84, 92))
            exp_a["real_rs_176"][f"{algo}_with"] = eval_predictions(
                [reconstruct_anchored_single(cl, "CTCTGGAA", 84, 84, 24, 3, algo) for cl in wi_cls_3], wi_refs_3, (84, 92)
            )
        if use_bbs:
            p_wo, _ = bbs_adapter.run_batch(wo_cls_3, 176, tmp_p, "rs_wo", workers=8, timeout=600)
            p_wi, _ = reconstruct_anchored_bbs_batch(wi_cls_3, ["CTCTGGAA"] * len(wi_cls_3), 84, 84, 24, 3, tmp_p, "rs_wi", threads=8)
            exp_a["real_rs_176"]["bbs_without"] = eval_predictions(p_wo, wo_refs_3, (84, 92))
            exp_a["real_rs_176"]["bbs_with"] = eval_predictions(p_wi, wi_refs_3, (84, 92))

        if args.ms_dir is not None:
            ms_refs_1k, ms_cls_1k = load_paired_centers_clusters(
                args.ms_dir / "Centers.txt", args.ms_dir / "Clusters.txt", 1000, 10, 10, 42
            )
            a0, a1 = 51, 59
            ms_anc = [r[a0:a1] for r in ms_refs_1k]
            exp_a["ms_nanopore_110"] = {}
            for algo in ["bma", "dbma", "poa"]:
                fn = {"bma": bma_single, "dbma": dbma_single, "poa": poa_single}[algo]
                exp_a["ms_nanopore_110"][f"{algo}_without"] = eval_predictions([fn(cl, 110) for cl in ms_cls_1k], ms_refs_1k, (a0, a1))
                exp_a["ms_nanopore_110"][f"{algo}_with"] = eval_predictions(
                    [reconstruct_anchored_single(cl, anc, a0, 110 - a1, 18, 3, algo) for cl, anc in zip(ms_cls_1k, ms_anc)],
                    ms_refs_1k,
                    (a0, a1),
                )
            if use_bbs:
                p_wo, _ = bbs_adapter.run_batch(ms_cls_1k, 110, tmp_p, "ms_wo", workers=8, timeout=600)
                p_wi, _ = reconstruct_anchored_bbs_batch(ms_cls_1k, ms_anc, a0, 110 - a1, 18, 3, tmp_p, "ms_wi", threads=8)
                exp_a["ms_nanopore_110"]["bbs_without"] = eval_predictions(p_wo, ms_refs_1k, (a0, a1))
                exp_a["ms_nanopore_110"]["bbs_with"] = eval_predictions(p_wi, ms_refs_1k, (a0, a1))

    (out_dir / "exp_a_positional.json").write_text(json.dumps(exp_a, indent=2) + "\n", encoding="ascii")

    # 2. Anchor length & search window sweeps (Fig. 3)
    print("\n=== Experiment B: Anchor Length & Search Window Sweeps ===")
    rng = random.Random(2026)
    base_strands = ["".join(rng.choice(BASES) for _ in range(176)) for _ in range(200)]
    lengths = [0, 2, 4, 6, 8, 10, 12]
    b1: dict = {"lengths": lengths, "nn_cov6": {}, "nn_cov10": {}}
    for alen in lengths:
        anc = make_prefix_suffix_disjoint_anchor(alen)
        l_len = (176 - alen) // 2
        r_len = 176 - alen - l_len
        strands = [s[:l_len] + anc + s[l_len + alen :] for s in base_strands]
        max_ed = 0 if alen <= 2 else (1 if alen == 4 else (2 if alen == 6 else 3))
        nn_reads_10 = nn_sample_clusters(strands, reads_per_strand=10, seed=100 + alen, device=args.device)
        for cov_key, cls_set in [("nn_cov6", [c[:6] for c in nn_reads_10]), ("nn_cov10", nn_reads_10)]:
            if alen == 0:
                p_d = [dbma_single(cl, 176) for cl in cls_set]
                p_p = [poa_single(cl, 176) for cl in cls_set]
                uniq_rate = 0.0
            else:
                p_d = [reconstruct_anchored_single(cl, anc, l_len, r_len, 24, max_ed, "dbma") for cl in cls_set]
                p_p = [reconstruct_anchored_single(cl, anc, l_len, r_len, 24, max_ed, "poa") for cl in cls_set]
                n_tot = sum(len(cl) for cl in cls_set)
                uniq_rate = 100.0 * sum(1 for cl in cls_set for r in cl if inspect_anchor_window(r, anc, l_len, 24)[1] == 1) / n_tot
            aslice = (l_len, l_len + alen) if alen > 0 else None
            b1[cov_key][str(alen)] = {
                "anchor": anc,
                "dbma_acc_pct": eval_predictions(p_d, strands, aslice)["non_anchor_hamming_acc_pct"],
                "poa_acc_pct": eval_predictions(p_p, strands, aslice)["non_anchor_hamming_acc_pct"],
                "unique_hit_pct": round(uniq_rate, 2),
            }

    windows = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 44]
    b2: dict = {"windows": windows, "real_rs_anchored": {}, "nn_176_anchored": {}}
    for label, refs_w, cls_w in [("real_rs_anchored", rs_wi_refs, rs_wi_cls), ("nn_176_anchored", rs_wi_refs, nn_wi_cls)]:
        drifts = [sp[2] - 84 for cl in cls_w for r in cl if (sp := split_read_general(r, "CTCTGGAA", 84, 44, 3)) is not None]
        b2[f"{label}_drift_stats"] = {
            "mean_drift": round(float(np.mean(drifts)), 3),
            "sd_drift": round(float(np.std(drifts)), 3),
            "p95_abs_drift": round(float(np.percentile(np.abs(drifts), 95)), 2),
        }
        for w in windows:
            scores, uniqs, tot = [], 0, 0
            for cl in cls_w:
                for r in cl:
                    d_min, n_best = inspect_anchor_window(r, "CTCTGGAA", 84, w)
                    scores.append(max(0, 8 - d_min))
                    uniqs += int(n_best == 1)
                    tot += 1
            p_d = [reconstruct_anchored_single(cl, "CTCTGGAA", 84, 84, w, 3, "dbma") for cl in cls_w]
            p_e = [reconstruct_anchored_single(cl, "CTCTGGAA", 84, 84, w, 3, "ensemble") for cl in cls_w]
            b2[label][str(w)] = {
                "mean_sim_score": round(float(np.mean(scores)), 4),
                "unique_best_pct": round(100.0 * uniqs / tot, 2),
                "dbma_acc_pct": eval_predictions(p_d, refs_w, (84, 92))["non_anchor_hamming_acc_pct"],
                "ensemble_acc_pct": eval_predictions(p_e, refs_w, (84, 92))["non_anchor_hamming_acc_pct"],
            }
    (out_dir / "exp_b_design.json").write_text(json.dumps({"anchor_length": b1, "window_width": b2}, indent=2) + "\n", encoding="ascii")

    # 3. Cross-dataset controlled single-threaded benchmark (Table 1)
    print("\n=== Experiment C: Cross-Dataset Controlled Single-Threaded Benchmark ===")
    datasets_c = [
        ("Our Wet-Lab RS (Nanopore, 176 nt)", rs_wo_refs, rs_wo_cls, rs_wi_refs, rs_wi_cls, 24, False),
        ("Seq2seqRNN-176 (Simulated, 176 nt)", rs_wo_refs, nn_wo_cls, rs_wi_refs, nn_wi_cls, 24, False),
    ]
    if args.ms_dir is not None:
        r_m, c_m = load_paired_centers_clusters(args.ms_dir / "Centers.txt", args.ms_dir / "Clusters.txt", 500, 10, 10, 42)
        datasets_c.insert(0, ("Microsoft (Nanopore, 110 nt)", r_m, c_m, r_m, c_m, 18, True))
    if args.chandak_dir is not None:
        r_c, c_c = load_paired_centers_clusters(args.chandak_dir / "Centers_chandak.txt", args.chandak_dir / "Clusters_chandak.txt", 500, 10, 10, 42)
        datasets_c.append(("Chandak et al. (Nanopore, 108 nt)", r_c, c_c, r_c, c_c, 18, True))
    if args.dnaformer_file is not None:
        r_d, c_d = load_dnaformer_binned(args.dnaformer_file, 500, 10, 10, 42)
        datasets_c.append(("DNAformer (Nanopore, 140 nt)", r_d, c_d, r_d, c_d, 20, True))

    exp_c: dict = {}
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td)
        for ds_name, wo_r, wo_c, wi_r, wi_c, win, mid_anc in datasets_c:
            L = len(wo_r[0])
            l_len = (L - 8) // 2
            r_len = L - 8 - l_len
            anc_list = [r[l_len : l_len + 8] for r in wi_r] if mid_anc else ["CTCTGGAA"] * len(wi_r)
            mean_ed = 100.0 * float(np.mean([Levenshtein.distance(rd, rf) / L for rf, cl in zip(wo_r, wo_c) for rd in cl]))
            row_out: dict = {"n_clusters": len(wo_r), "strand_len": L, "mean_read_edit_rate_pct": round(mean_ed, 2), "algorithms": {}}
            for algo in ["bma", "dbma", "poa", "ensemble"]:
                fn = {"bma": bma_single, "dbma": dbma_single, "poa": poa_single, "ensemble": ensemble_single}[algo]
                t0 = time.perf_counter()
                p_wo = [fn(cl, L) for cl in wo_c]
                dt_wo = time.perf_counter() - t0
                t0 = time.perf_counter()
                p_wi = [reconstruct_anchored_single(cl, anc, l_len, r_len, win, 3, algo) for cl, anc in zip(wi_c, anc_list)]
                dt_wi = time.perf_counter() - t0
                m_wo, m_wi = eval_predictions(p_wo, wo_r, (l_len, l_len + 8)), eval_predictions(p_wi, wi_r, (l_len, l_len + 8))
                row_out["algorithms"][algo] = {
                    "without": {"hamming_acc_pct": m_wo["non_anchor_hamming_acc_pct"], "exact_pct": m_wo["exact_strand_pct"], "ms_per_cluster": round(1000.0 * dt_wo / len(wo_c), 3)},
                    "with": {"hamming_acc_pct": m_wi["non_anchor_hamming_acc_pct"], "exact_pct": m_wi["exact_strand_pct"], "ms_per_cluster": round(1000.0 * dt_wi / len(wi_c), 3)},
                }
            if use_bbs:
                tag = ds_name.split()[0].lower()
                t0 = time.perf_counter()
                p_wo_b, _ = bbs_adapter.run_batch(wo_c, L, tmp_p, f"{tag}_wo", workers=1, timeout=600)
                dt_wo_b = time.perf_counter() - t0
                p_wi_b, dt_wi_b = reconstruct_anchored_bbs_batch(wi_c, anc_list, l_len, r_len, win, 3, tmp_p, f"{tag}_wi", threads=1)
                m_wo_b, m_wi_b = eval_predictions(p_wo_b, wo_r, (l_len, l_len + 8)), eval_predictions(p_wi_b, wi_r, (l_len, l_len + 8))
                row_out["algorithms"]["bbs"] = {
                    "without": {"hamming_acc_pct": m_wo_b["non_anchor_hamming_acc_pct"], "exact_pct": m_wo_b["exact_strand_pct"], "ms_per_cluster": round(1000.0 * dt_wo_b / len(wo_c), 3)},
                    "with": {"hamming_acc_pct": m_wi_b["non_anchor_hamming_acc_pct"], "exact_pct": m_wi_b["exact_strand_pct"], "ms_per_cluster": round(1000.0 * dt_wi_b / len(wi_c), 3)},
                }
            exp_c[ds_name] = row_out
    (out_dir / "exp_c_cross_dataset.json").write_text(json.dumps(exp_c, indent=2) + "\n", encoding="ascii")
    print(f"\nSaved cluster benchmarks -> {out_dir}")


if __name__ == "__main__":
    main()
