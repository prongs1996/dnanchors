#!/usr/bin/env python3
"""Comprehensive validation of the retrained 176-bp Seq2seqRNN simulator.

Evaluates:
1. Edit-rate breakdown (S/I/D/Total), edit-distance distribution, and read-length distribution
   comparing held-out 176-bp real test reads vs. NN-synthesized reads.
2. Positional error spread across all 176 base positions (total, S, I, D; quarters; 5'/mid/3').
3. DBMA trace reconstruction performance (per-position error curve, avg error rate,
   perfect strand count, mean abs positional difference) at coverage=5 and coverage=10.
4. Generalization to completely unseen 176-bp RS baba_smol strands (without-anchors and
   with-anchors), including anchor-split rate and standalone DBMA accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import Levenshtein
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

NN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(NN_DIR))

from models.models import get_model
from utils import S2sTokenizer, read_json

REPO_ROOT = NN_DIR.parent
RECON_PATH = REPO_ROOT / "third_party/reconstruction/recon.py"
RS_WITHOUT_REF = REPO_ROOT / "data/references/rs_without_anchors_216nt.txt"
RS_WITH_REF = REPO_ROOT / "data/references/rs_with_anchors_216nt.txt"

_RECON_MOD = None


def _get_recon():
    global _RECON_MOD
    if _RECON_MOD is None:
        p = str(RECON_PATH.parent)
        if p not in sys.path:
            sys.path.insert(0, p)
        spec = importlib.util.spec_from_file_location("patched_recon", RECON_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RECON_MOD = mod
    return _RECON_MOD


def dbma_reconstruct(reads: list[str], length: int) -> str:
    mod = _get_recon()
    fwd = mod.recover_strand(list(reads), length)
    rev = mod.recover_strand([r[::-1] for r in reads], length)[::-1]
    split = max(0, length // 2 - 1)
    seq = fwd[:split] + rev[split:length]
    if len(seq) >= length:
        return seq[:length]
    pad = seq[-1] if seq else "A"
    return seq + pad * (length - len(seq))


def _dbma_job(args: tuple[list[str], int]) -> str:
    reads, length = args
    return dbma_reconstruct(reads, length)


def split_anchor(read: str, anchor: str = "CTCTGGAA", position: int = 84, window: int = 24, edits: int = 3):
    start_min = max(0, position - window)
    start_max = min(len(read), position + window)
    hits = []
    start = read.find(anchor, start_min)
    while 0 <= start <= start_max:
        hits.append(start)
        start = read.find(anchor, start + 1)
    if hits:
        start = min(hits, key=lambda x: (abs(x - position), x))
        return read[:start], read[start + len(anchor) :], start, 0
    best = None
    chosen = None
    for s in range(start_min, start_max + 1):
        for seg_len in range(len(anchor) - edits, len(anchor) + edits + 1):
            e = s + seg_len
            if e > len(read):
                continue
            d = Levenshtein.distance(read[s:e], anchor, score_cutoff=edits)
            if d > edits:
                continue
            score = (d, abs(s + seg_len / 2 - (position + len(anchor) / 2)), abs(seg_len - len(anchor)), s)
            if best is None or score < best:
                best = score
                chosen = (s, e, d)
    if chosen is None:
        return None
    s, e, d = chosen
    return read[:s], read[e:], s, d


def _dbma_anchored_job(reads: list[str]) -> tuple[str, int]:
    splits = [x for r in reads if (x := split_anchor(r)) is not None]
    if not splits:
        return "A" * 168, 0
    left = dbma_reconstruct([x[0] for x in splits], 84)
    right = dbma_reconstruct([x[1] for x in splits], 84)
    return left + right, len(splits)


def detokenize_dna(ids: list[int], min_len: int, max_len: int, rng: random.Random) -> str:
    decode = {4: "A", 5: "T", 6: "C", 7: "G"}
    bases: list[str] = []
    started = False
    for token in ids:
        if len(bases) >= max_len:
            break
        if not started and token == 1:
            started = True
            continue
        started = True
        if len(bases) >= min_len and token in (0, 2):
            break
        base = decode.get(token)
        if base is None:
            if len(bases) < min_len:
                base = rng.choice("ACGT")
            else:
                continue
        bases.append(base)
    return "".join(bases)


def load_model(model_dir: Path, device: torch.device):
    hparam_json = model_dir / "hparam.json"
    if hparam_json.is_file():
        hparam = json.loads(hparam_json.read_text())
    else:
        hparam = {
            "model_name": "Seq2seqRNN",
            "model_args": {
                "vocab_size": 8,
                "hidden_size": 128,
                "enc_rnn_layer": 1,
                "dec_rnn_layer": 1,
                "bi_enc": True,
            },
        }
    model = get_model(hparam["model_name"], hparam).to(device)
    model.load_state_dict(torch.load(model_dir / "checkpoint.pth", map_location=device, weights_only=True))
    model.eval()
    return model, hparam


@torch.no_grad()
def sample_reads_gpu(
    model: torch.nn.Module,
    clean_strands: list[str],
    coverage: int,
    device: torch.device,
    *,
    min_len: int = 140,
    max_len: int = 212,
    batch_size: int = 256,
    seed: int = 1234,
) -> list[list[str]]:
    """Fast GPU autoregressive sampling using torch.multinomial."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tok = S2sTokenizer()
    rng = random.Random(seed + 7919)
    all_reads: list[list[str]] = [[] for _ in clean_strands]

    for start in range(0, len(clean_strands), batch_size):
        batch = clean_strands[start : start + batch_size]
        enc_inp = torch.tensor(tok.batch_tokenize(batch), dtype=torch.long, device=device)
        enc_out, _ = model.encoder(enc_inp)
        B = enc_out.shape[0]
        enc_len = torch.tensor([enc_out.shape[1]], dtype=torch.long, device=device)

        # Sample `coverage` copies per strand; vectorize by repeating enc_out if memory allows
        chunk_cov = max(1, min(coverage, 1024 // max(1, B)))
        done_cov = 0
        while done_cov < coverage:
            cur_cov = min(chunk_cov, coverage - done_cov)
            # Repeat interleave: [B * cur_cov, L, D]
            e_out = enc_out.repeat_interleave(cur_cov, dim=0)
            N = e_out.shape[0]
            model.decoder.attn.reset()
            context = torch.zeros(N, model.decoder.attn_dim, device=device)
            hs = None
            cur_tok = torch.ones(N, dtype=torch.long, device=device)  # <bos> = 1
            generated = torch.empty((N, max_len), dtype=torch.long, device=device)
            finished = torch.zeros(N, dtype=torch.bool, device=device)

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
                base_idx = b_idx * cur_cov
                for c_idx in range(cur_cov):
                    ids = [1] + gen_cpu[base_idx + c_idx]
                    all_reads[start + b_idx].append(detokenize_dna(ids, min_len=min_len, max_len=max_len, rng=rng))
            done_cov += cur_cov

    return all_reads


def analyze_error_spread(refs: list[str], clusters: list[list[str]]) -> dict:
    ref_len = len(refs[0])
    pos_s = np.zeros(ref_len, dtype=np.float64)
    pos_d = np.zeros(ref_len, dtype=np.float64)
    pos_i = np.zeros(ref_len + 1, dtype=np.float64)
    lens: list[int] = []
    eds: list[int] = []
    n_reads = 0
    for ref, reads in zip(refs, clusters):
        for r in reads:
            n_reads += 1
            lens.append(len(r))
            ops = Levenshtein.editops(ref, r)
            eds.append(len(ops))
            for op, rpos, _ in ops:
                if op == "replace":
                    pos_s[rpos] += 1
                elif op == "delete":
                    pos_d[rpos] += 1
                elif op == "insert":
                    pos_i[rpos] += 1
    pos_s_rate = pos_s / n_reads
    pos_d_rate = pos_d / n_reads
    pos_i_rate = pos_i[:ref_len] / n_reads
    pos_tot_rate = pos_s_rate + pos_d_rate + pos_i_rate
    q = ref_len // 4
    return {
        "n_reads": n_reads,
        "ref_len": ref_len,
        "mean_len": float(np.mean(lens)),
        "std_len": float(np.std(lens)),
        "min_len": int(min(lens)),
        "max_len": int(max(lens)),
        "len_quantiles": [float(x) for x in np.quantile(lens, [0.05, 0.25, 0.5, 0.75, 0.95])],
        "mean_ed": float(np.mean(eds)),
        "std_ed": float(np.std(eds)),
        "ed_quantiles": [float(x) for x in np.quantile(eds, [0.05, 0.25, 0.5, 0.75, 0.95])],
        "sub_pct": float(100.0 * pos_s.sum() / (n_reads * ref_len)),
        "ins_pct": float(100.0 * pos_i.sum() / (n_reads * ref_len)),
        "del_pct": float(100.0 * pos_d.sum() / (n_reads * ref_len)),
        "total_pct": float(100.0 * (pos_s.sum() + pos_i.sum() + pos_d.sum()) / (n_reads * ref_len)),
        "quarter_pct": [float(round(100.0 * pos_tot_rate[k * q : (k + 1) * q].mean(), 3)) for k in range(4)],
        "ends_first10_mid10_last10_pct": [
            float(round(100.0 * pos_tot_rate[:10].mean(), 3)),
            float(round(100.0 * pos_tot_rate[ref_len // 2 - 5 : ref_len // 2 + 5].mean(), 3)),
            float(round(100.0 * pos_tot_rate[-10:].mean(), 3)),
        ],
        "pos_total_rate": pos_tot_rate.tolist(),
        "pos_sub_rate": pos_s_rate.tolist(),
        "pos_ins_rate": pos_i_rate.tolist(),
        "pos_del_rate": pos_d_rate.tolist(),
        "lengths": lens,
        "eds": eds,
    }


def evaluate_dbma(refs: list[str], clusters: list[list[str]], coverage: int, workers: int = 8) -> dict:
    ref_len = len(refs[0])
    jobs = [(cl[:coverage], ref_len) for cl in clusters]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reconstructed = list(pool.map(_dbma_job, jobs, chunksize=16))
    pos_err = np.zeros(ref_len, dtype=np.float64)
    perfect = 0
    hamming_list = []
    for ref, rec in zip(refs, reconstructed):
        if rec == ref:
            perfect += 1
        h = 0
        for j in range(ref_len):
            if ref[j] != rec[j]:
                pos_err[j] += 1
                h += 1
        hamming_list.append(h)
    pos_err /= len(refs)
    return {
        "coverage": coverage,
        "n_clusters": len(refs),
        "avg_error_rate": float(pos_err.mean()),
        "perfect_strand": int(perfect),
        "perfect_pct": float(100.0 * perfect / len(refs)),
        "mean_hamming": float(np.mean(hamming_list)),
        "median_hamming": float(np.median(hamming_list)),
        "pos_error_rate": pos_err.tolist(),
    }


def plot_validation(out_dir: Path, real_err: dict, syn_err: dict, recon_results: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

    # 1. Positional error spread (Total + S/I/D)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    x = np.arange(real_err["ref_len"])
    axes[0].plot(x, 100 * np.array(real_err["pos_total_rate"]), label="Real 176-bp test", color="#2B5B84", lw=1.6)
    axes[0].plot(x, 100 * np.array(syn_err["pos_total_rate"]), label="Seq2seqRNN-176", color="#E05A47", lw=1.6, alpha=0.88)
    axes[0].set_ylabel("Total edit rate (%)")
    axes[0].set_title("Positional Error Spread Across 176 Bases (Real Test vs. Seq2seqRNN-176)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    for key, label, col in [
        ("pos_sub_rate", "Sub", "#6875F5"),
        ("pos_ins_rate", "Ins", "#13A88A"),
        ("pos_del_rate", "Del", "#D97706"),
    ]:
        axes[1].plot(x, 100 * np.array(real_err[key]), label=f"Real {label}", color=col, lw=1.4)
        axes[1].plot(x, 100 * np.array(syn_err[key]), label=f"RNN {label}", color=col, lw=1.4, ls="--", alpha=0.85)
    axes[1].set_xlabel("Reference base position (0..175)")
    axes[1].set_ylabel("Event rate (%)")
    axes[1].set_title("Per-Position Substitution / Insertion / Deletion Rates")
    axes[1].grid(alpha=0.3)
    axes[1].legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "error_spread_176.png", dpi=150)
    plt.close(fig)

    # 2. Read length & edit distance distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    len_bins = np.arange(155, 196, 1)
    axes[0].hist(real_err["lengths"], bins=len_bins, density=True, alpha=0.55, label=f"Real (μ={real_err['mean_len']:.2f}, σ={real_err['std_len']:.2f})", color="#2B5B84")
    axes[0].hist(syn_err["lengths"], bins=len_bins, density=True, alpha=0.55, label=f"RNN (μ={syn_err['mean_len']:.2f}, σ={syn_err['std_len']:.2f})", color="#E05A47")
    axes[0].set_xlabel("Read length (bp)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Read Length Distribution")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    ed_bins = np.arange(0, 35, 1)
    axes[1].hist(real_err["eds"], bins=ed_bins, density=True, alpha=0.55, label=f"Real (μ={real_err['mean_ed']:.2f})", color="#2B5B84")
    axes[1].hist(syn_err["eds"], bins=ed_bins, density=True, alpha=0.55, label=f"RNN (μ={syn_err['mean_ed']:.2f})", color="#E05A47")
    axes[1].set_xlabel("Edit distance to reference")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Per-Read Edit Distance Distribution")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "length_and_edit_dist.png", dpi=150)
    plt.close(fig)

    # 3. DBMA reconstruction comparison curves (cov=5 and cov=10)
    for cov_key, comp in recon_results.items():
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        ax.plot(x, comp["real"]["pos_error_rate"], label=f"Real test (avg={comp['real']['avg_error_rate']:.4f}, perf={comp['real']['perfect_strand']}/{comp['real']['n_clusters']})", color="#2B5B84", lw=1.8)
        ax.plot(x, comp["syn"]["pos_error_rate"], label=f"Seq2seqRNN-176 (avg={comp['syn']['avg_error_rate']:.4f}, perf={comp['syn']['perfect_strand']}/{comp['syn']['n_clusters']})", color="#E05A47", lw=1.8, alpha=0.9)
        ax.set_xlabel("Reference base position (0..175)")
        ax.set_ylabel("DBMA positional error rate")
        ax.set_title(f"DBMA Reconstruction Comparison at Coverage {comp['coverage']} (mean |diff| = {comp['avg_pos_error_rate_dif']:.4f})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9.5)
        fig.tight_layout()
        fig.savefig(out_dir / f"recon_compare_{cov_key}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=NN_DIR / "results/ms_nano_176/Seq2seqRNN")
    parser.add_argument("--test-path", type=Path, default=NN_DIR / "data/Microsoft_Nanopore_176/test.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, hparam = load_model(args.model_dir, device)

    # 1. Held-out 1,000 test clusters
    test_data = read_json(str(args.test_path))
    test_ids = list(test_data.keys())
    test_refs = [test_data[k]["ref"] for k in test_ids]
    real_clusters = [test_data[k]["syn"] for k in test_ids]
    max_cov = min(len(c) for c in real_clusters)

    t0 = time.time()
    syn_clusters = sample_reads_gpu(
        model, test_refs, coverage=max_cov, device=device, min_len=140, max_len=212, batch_size=256, seed=args.seed
    )
    gen_sec = time.time() - t0
    print(f"Generated {len(test_refs) * max_cov:,} 176-bp test reads in {gen_sec:.2f}s ({len(test_refs) * max_cov / gen_sec:.0f} reads/s)", flush=True)

    # Save synthesized test set (first 5 reads/cluster to match original convention)
    syn_json = {k: {"ref": ref, "syn": syn[:5]} for k, ref, syn in zip(test_ids, test_refs, syn_clusters)}
    (args.model_dir / "synthesized.json").write_text(json.dumps(syn_json), encoding="ascii")

    # 2. Error spread analysis
    real_err = analyze_error_spread(test_refs, real_clusters)
    syn_err = analyze_error_spread(test_refs, syn_clusters)
    pos_abs_diff = float(np.mean(np.abs(np.array(real_err["pos_total_rate"]) - np.array(syn_err["pos_total_rate"]))))
    pos_max_diff = float(np.max(np.abs(np.array(real_err["pos_total_rate"]) - np.array(syn_err["pos_total_rate"]))))

    # 3. DBMA reconstruction evaluation at coverage 5 and 10
    recon_results = {}
    for cov in (5, 10):
        if cov <= max_cov:
            r_real = evaluate_dbma(test_refs, real_clusters, cov, workers=args.workers)
            r_syn = evaluate_dbma(test_refs, syn_clusters, cov, workers=args.workers)
            diff = float(np.mean(np.abs(np.array(r_real["pos_error_rate"]) - np.array(r_syn["pos_error_rate"]))))
            recon_results[f"cov{cov}"] = {
                "coverage": cov,
                "real": r_real,
                "syn": r_syn,
                "avg_pos_error_rate_dif": diff,
            }

    # Save original-format recon_compare.json (for cov=5)
    if "cov5" in recon_results:
        c5 = recon_results["cov5"]
        (args.model_dir / "recon_compare.json").write_text(
            json.dumps(
                {
                    "avg_error_rate": c5["syn"]["avg_error_rate"],
                    "perfect_strand": c5["syn"]["perfect_strand"],
                    "ref_avg_error_rate": c5["real"]["avg_error_rate"],
                    "ref_perfect_strand": c5["real"]["perfect_strand"],
                    "avg_pos_error_rate_dif": c5["avg_pos_error_rate_dif"],
                },
                indent=4,
            )
            + "\n",
            encoding="ascii",
        )

    plot_validation(args.model_dir, real_err, syn_err, recon_results)

    # 4. Generalization check on unseen RS baba_smol strands (without & with anchors)
    rs_report = {}
    for label, ref_path, anchored in [
        ("without-anchors", RS_WITHOUT_REF, False),
        ("with-anchors", RS_WITH_REF, True),
    ]:
        refs = [l.strip()[20:-20] for l in ref_path.read_text().splitlines() if l.strip()]
        assert len(refs) == 255 and {len(r) for r in refs} == {176}
        reads = sample_reads_gpu(model, refs, coverage=15, device=device, min_len=140, max_len=212, batch_size=255, seed=args.seed + 100)
        err = analyze_error_spread(refs, reads)
        entry = {
            "mean_len": err["mean_len"],
            "std_len": err["std_len"],
            "mean_ed": err["mean_ed"],
            "sub_pct": err["sub_pct"],
            "ins_pct": err["ins_pct"],
            "del_pct": err["del_pct"],
            "total_pct": err["total_pct"],
            "quarter_pct": err["quarter_pct"],
            "ends_first10_mid10_last10_pct": err["ends_first10_mid10_last10_pct"],
            "anchor_window_84_92_pct": float(round(100.0 * np.mean(err["pos_total_rate"][84:92]), 3)),
        }
        if anchored:
            # Check anchor split success rate across all 255*15 reads
            all_r = [r for cl in reads for r in cl]
            hits = sum(split_anchor(r) is not None for r in all_r)
            entry["anchor_split_rate_pct"] = float(100.0 * hits / len(all_r))
            # Standalone DBMA reconstruction accuracy at cov 5, 10, 15 (oracle clusters)
            targets = [r[:84] + r[92:] for r in refs]
            dbma_cov = {}
            for cov in (5, 10, 15):
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    out = list(pool.map(_dbma_anchored_job, [cl[:cov] for cl in reads], chunksize=8))
                recs = [x[0] for x in out]
                exact = sum(a == b for a, b in zip(recs, targets))
                base_errs = sum(sum(c1 != c2 for c1, c2 in zip(a, b)) for a, b in zip(recs, targets))
                dbma_cov[f"cov{cov}"] = {
                    "exact_strands": exact,
                    "avg_base_error_pct": float(100.0 * base_errs / (255 * 168)),
                }
            entry["oracle_cluster_dbma"] = dbma_cov
        else:
            dbma_cov = {}
            for cov in (5, 10, 15):
                res = evaluate_dbma(refs, reads, cov, workers=args.workers)
                dbma_cov[f"cov{cov}"] = {
                    "exact_strands": res["perfect_strand"],
                    "avg_base_error_pct": float(100.0 * res["avg_error_rate"]),
                }
            entry["oracle_cluster_dbma"] = dbma_cov
        rs_report[label] = entry

    # Compact summary (omit huge raw arrays)
    def slim_err(e: dict) -> dict:
        return {k: v for k, v in e.items() if k not in ("lengths", "eds", "pos_total_rate", "pos_sub_rate", "pos_ins_rate", "pos_del_rate")}

    def slim_recon(r: dict) -> dict:
        return {
            "coverage": r["coverage"],
            "avg_pos_error_rate_dif": r["avg_pos_error_rate_dif"],
            "real": {k: v for k, v in r["real"].items() if k != "pos_error_rate"},
            "syn": {k: v for k, v in r["syn"].items() if k != "pos_error_rate"},
        }

    report = {
        "model_dir": str(args.model_dir),
        "test_path": str(args.test_path),
        "hparam": hparam,
        "generation_seconds": gen_sec,
        "test_error_spread": {
            "real": slim_err(real_err),
            "syn": slim_err(syn_err),
            "mean_abs_pos_error_diff_pct": 100.0 * pos_abs_diff,
            "max_abs_pos_error_diff_pct": 100.0 * pos_max_diff,
        },
        "test_dbma_reconstruction": {k: slim_recon(v) for k, v in recon_results.items()},
        "unseen_rs_baba_smol": rs_report,
    }
    (args.model_dir / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
