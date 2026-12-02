#!/usr/bin/env python3
"""GPU/CPU deterministic wrapper for generating noisy 176-nt reads with Seq2seqRNN-176."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import Levenshtein
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NN_DIR = REPO_ROOT / "simulator"
DEFAULT_MODEL_DIR = REPO_ROOT / "simulator/checkpoints/seq2seq_rnn_176"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _ModelCache:
    key: tuple[str, str, str] | None = None
    model: torch.nn.Module | None = None
    hparam: dict[str, Any] | None = None


def load_seq2seq_model(
    nn_dir: Path = DEFAULT_NN_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    device: str = "cuda",
):
    key = (str(nn_dir.resolve()), str(model_dir.resolve()), device)
    if _ModelCache.key == key and _ModelCache.model is not None:
        return _ModelCache.model, _ModelCache.hparam

    nn_str = str(nn_dir.resolve())
    if nn_str not in sys.path:
        sys.path.insert(0, nn_str)
    from models.models import get_model  # type: ignore

    ckpt = model_dir / "checkpoint.pth"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing Seq2seqRNN-176 checkpoint: {ckpt}")

    hparam_json = model_dir / "hparam.json"
    if hparam_json.is_file():
        hparam = json.loads(hparam_json.read_text(encoding="ascii"))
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
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = get_model(hparam["model_name"], hparam).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    model.eval()
    _ModelCache.key = key
    _ModelCache.model = model
    _ModelCache.hparam = hparam
    return model, hparam


def _detokenize_dna(ids: list[int], min_len: int, max_len: int, rng: random.Random) -> str:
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


@torch.no_grad()
def generate_noisy_pool(
    clean_strands: list[str],
    *,
    coverage: int,
    noise_seed: int,
    shuffle_seed: int,
    nn_dir: Path = DEFAULT_NN_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    device: str = "cuda",
    min_len: int = 140,
    max_len: int = 212,
    batch_size: int = 255,
    audit_sample: int = 2000,
) -> tuple[list[str], dict[str, Any]]:
    """Generate `len(clean_strands) * coverage` noisy reads and shuffle deterministically."""
    model, hparam = load_seq2seq_model(nn_dir, model_dir, device)
    dev = next(model.parameters()).device

    random.seed(noise_seed)
    np.random.seed(noise_seed % (2**32))
    torch.manual_seed(noise_seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(noise_seed)

    encode = {"A": 4, "T": 5, "C": 6, "G": 7}
    rng = random.Random(noise_seed + 7919)

    pairs: list[tuple[str, str]] = []
    for start in range(0, len(clean_strands), batch_size):
        batch = clean_strands[start : start + batch_size]
        max_in = max(len(s) for s in batch) + 2
        toks = [[1] + [encode[c] for c in s] + [2] + [0] * (max_in - len(s) - 2) for s in batch]
        enc_inp = torch.tensor(toks, dtype=torch.long, device=dev)
        enc_out, _ = model.encoder(enc_inp)
        B = enc_out.shape[0]
        enc_len = torch.tensor([enc_out.shape[1]], dtype=torch.long, device=dev)

        chunk_cov = max(1, min(coverage, 1024 // max(1, B)))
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
                    read = _detokenize_dna([1] + gen_cpu[base_idx + c_idx], min_len, max_len, rng)
                    per_strand[b_idx].append(read)
            done += cur

        for ref, reads_i in zip(batch, per_strand):
            for r in reads_i:
                pairs.append((ref, r))

    audit_rng = random.Random(noise_seed + 99991)
    sample = audit_rng.sample(pairs, min(len(pairs), audit_sample))
    s_tot = i_tot = d_tot = bases = 0
    lens = []
    for ref, read in sample:
        lens.append(len(read))
        bases += len(ref)
        for op, _, _ in Levenshtein.editops(ref, read):
            if op == "replace":
                s_tot += 1
            elif op == "insert":
                i_tot += 1
            elif op == "delete":
                d_tot += 1

    reads = [r for _, r in pairs]
    random.Random(shuffle_seed).shuffle(reads)

    meta = {
        "simulator": "Seq2seqRNN-176",
        "nn_dir": str(nn_dir.resolve()),
        "model_dir": str(model_dir.resolve()),
        "checkpoint_sha256": sha256_file(model_dir / "checkpoint.pth"),
        "model_args": hparam["model_args"],
        "device": str(dev),
        "source_coverage": coverage,
        "noise_seed": noise_seed,
        "shuffle_seed": shuffle_seed,
        "min_len": min_len,
        "max_len": max_len,
        "anchor": "CTCTGGAA",
        "pool_audit": {
            "sampled_reads": len(sample),
            "mean_len": float(np.mean(lens)),
            "std_len": float(np.std(lens)),
            "sub_pct": float(100.0 * s_tot / bases),
            "ins_pct": float(100.0 * i_tot / bases),
            "del_pct": float(100.0 * d_tot / bases),
            "total_pct": float(100.0 * (s_tot + i_tot + d_tot) / bases),
        },
    }
    return reads, meta
