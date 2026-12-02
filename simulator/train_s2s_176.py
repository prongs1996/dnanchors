#!/usr/bin/env python3
"""Train the DNAStorageToolkit Seq2seqRNN simulator on 176-bp Nanopore data.

Uses the exact Seq2seqRNN architecture from models/models.py and S2sDataset from
dataset.py, without requiring legacy optional dependencies (mlconfig/tensorboard).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

NN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(NN_DIR))

from models.models import get_model
from utils import EarlyStopping, S2sTokenizer, read_json


class S2sDataset(Dataset):
    """Exact S2sDataset logic from dataset.py without unused pandas import."""

    def __init__(self, data_path: str, split: str = "train") -> None:
        assert split in ("train", "valid", "test")
        data = read_json(data_path)
        self.data = [(v["ref"], s) for v in data.values() for s in v["syn"]]
        self.tokenizer = S2sTokenizer()
        self.vocab_size = 8

    def __getitem__(self, idx: int) -> list[str]:
        clean, noisy = self.data[idx]
        return [clean, noisy]

    def __len__(self) -> int:
        return len(self.data)

    def collate_fn(self, batch: list[list[str]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_clean = [i[0] for i in batch]
        b_noisy = [i[1] for i in batch]
        b_clean_ids = torch.tensor(self.tokenizer.batch_tokenize(b_clean), dtype=torch.long)
        b_noisy_ids = torch.tensor(self.tokenizer.batch_tokenize(b_noisy), dtype=torch.long)
        enc_inp = b_clean_ids
        dec_inp = b_noisy_ids
        label = torch.zeros_like(dec_inp)
        label[:, :-1] = dec_inp[:, 1:]
        return enc_inp, dec_inp, label


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def eval_loss(net: nn.Module, loader: DataLoader, loss_func: nn.Module, device: torch.device) -> float:
    net.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for enc_inp, dec_inp, label in loader:
            enc_inp = enc_inp.to(device, non_blocking=True)
            dec_inp = dec_inp.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            out, _ = net(enc_inp, dec_inp)
            loss = loss_func(out.permute(0, 2, 1), label)
            total_loss += loss.item()
            total_batches += 1
    return total_loss / max(1, total_batches)


def write_hparam_yaml(path: Path, cfg: dict) -> None:
    lines = [
        f"model_name: {cfg['model_name']}",
        f"output_dir: {cfg['output_dir']}",
        f"dataset_root: {cfg['dataset_root']}",
        f"train_path: {cfg['train_path']}",
        f"valid_path: {cfg['valid_path']}",
        f"test_path: {cfg['test_path']}",
        "dataset_class: S2sDataset",
        f"vocab_size: {cfg['model_args']['vocab_size']}",
        f"d_model: {cfg['model_args']['hidden_size']}",
        "model_args:",
        f"  vocab_size: {cfg['model_args']['vocab_size']}",
        f"  hidden_size: {cfg['model_args']['hidden_size']}",
        f"  enc_rnn_layer: {cfg['model_args']['enc_rnn_layer']}",
        f"  dec_rnn_layer: {cfg['model_args']['dec_rnn_layer']}",
        f"  bi_enc: {str(cfg['model_args']['bi_enc']).lower()}",
        f"EPOCH: {cfg['epochs']}",
        f"batch_size: {cfg['batch_size']}",
        f"LR: {cfg['lr']}",
        f"WEIGHT_DECAY: {cfg['weight_decay']}",
        f"grad_clip: {cfg['grad_clip']}",
        f"ignore_pad_index: {cfg['ignore_pad_index']}",
        f"seed: {cfg['seed']}",
        f"generation_coverage: {cfg['generation_coverage']}",
        f"generate_bs: {cfg['generate_bs']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=NN_DIR / "data/Microsoft_Nanopore_176")
    parser.add_argument("--output-dir", type=Path, default=NN_DIR / "results/ms_nano_176/Seq2seqRNN")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--enc-layers", type=int, default=1)
    parser.add_argument("--dec-layers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.dataset_root / "train.json"
    valid_path = args.dataset_root / "valid.json"
    test_path = args.dataset_root / "test.json"

    g = torch.Generator()
    g.manual_seed(args.seed)

    print(f"Loading datasets from {args.dataset_root}...", flush=True)
    ds_train = S2sDataset(str(train_path), split="train")
    ds_valid = S2sDataset(str(valid_path), split="valid")
    ds_test = S2sDataset(str(test_path), split="test")
    print(f"Dataset pairs: train={len(ds_train):,}, valid={len(ds_valid):,}, test={len(ds_test):,}", flush=True)

    train_loader = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=g,
        collate_fn=ds_train.collate_fn,
    )
    valid_loader = DataLoader(
        ds_valid,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=ds_valid.collate_fn,
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=ds_test.collate_fn,
    )

    hparam = {
        "model_name": "Seq2seqRNN",
        "output_dir": str(args.output_dir),
        "dataset_root": str(args.dataset_root),
        "train_path": str(train_path),
        "valid_path": str(valid_path),
        "test_path": str(test_path),
        "model_args": {
            "vocab_size": 8,
            "hidden_size": args.hidden_size,
            "enc_rnn_layer": args.enc_layers,
            "dec_rnn_layer": args.dec_layers,
            "bi_enc": True,
        },
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "ignore_pad_index": True,
        "seed": args.seed,
        "generation_coverage": 5,
        "generate_bs": 128,
    }
    write_hparam_yaml(args.output_dir / "hparam.yaml", hparam)
    (args.output_dir / "hparam.json").write_text(json.dumps(hparam, indent=2) + "\n", encoding="ascii")

    net = get_model("Seq2seqRNN", hparam).to(device)
    param_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
    (args.output_dir / "net_params.txt").write_text(f"{net}\nNum of param: {param_num:,}\n", encoding="ascii")
    print(f"Device: {device} | Trainable params: {param_num:,}", flush=True)

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )
    loss_func = nn.CrossEntropyLoss(ignore_index=0)
    early_stopping = EarlyStopping(patience=args.patience, verbose=True, savefolder=str(args.output_dir))

    log_path = args.output_dir / "log.txt"
    log_path.write_text("", encoding="ascii")
    history: list[dict] = []

    t0 = time.time()
    val0 = eval_loss(net, valid_loader, loss_func, device)
    tst0 = eval_loss(net, test_loader, loss_func, device)
    line0 = f"Epoch: 0 | Training Loss: inf | Validation Loss: {val0:.4f} | Test Loss: {tst0:.4f} | LR: {args.lr:.6f} | Elapsed: {time.time()-t0:.1f}s\n"
    print(line0, end="", flush=True)
    with log_path.open("a", encoding="ascii") as lf:
        lf.write(line0)

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        net.train()
        running_loss = 0.0
        n_batches = 0
        for enc_inp, dec_inp, label in train_loader:
            enc_inp = enc_inp.to(device, non_blocking=True)
            dec_inp = dec_inp.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            out, _ = net(enc_inp, dec_inp)
            loss = loss_func(out.permute(0, 2, 1), label)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        avg_train = running_loss / max(1, n_batches)
        avg_valid = eval_loss(net, valid_loader, loss_func, device)
        avg_test = eval_loss(net, test_loader, loss_func, device)
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_valid)
        ep_sec = time.time() - ep_start

        log_line = (
            f"Epoch: {epoch} | Training Loss: {avg_train:.4f} | "
            f"Validation Loss: {avg_valid:.4f} | Test Loss: {avg_test:.4f} | "
            f"LR: {cur_lr:.6f} | EpochSec: {ep_sec:.1f}s\n"
        )
        print(log_line, end="", flush=True)
        with log_path.open("a", encoding="ascii") as lf:
            lf.write(log_line)
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train,
                "valid_loss": avg_valid,
                "test_loss": avg_test,
                "lr": cur_lr,
                "seconds": ep_sec,
            }
        )

        early_stopping(avg_valid, net, epoch)
        if early_stopping.early_stop:
            msg = f"Early stop at epoch {epoch}. Best model from epoch {early_stopping.best_epoch} (val_loss={early_stopping.val_loss_min:.4f})\n"
            print(msg, end="", flush=True)
            with log_path.open("a", encoding="ascii") as lf:
                lf.write(msg)
            break

    summary = {
        "best_epoch": early_stopping.best_epoch,
        "best_valid_loss": float(early_stopping.val_loss_min),
        "total_seconds": time.time() - t0,
        "epochs_run": len(history),
        "history": history,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(f"Training complete in {summary['total_seconds']:.1f}s. Best epoch: {summary['best_epoch']} (val={summary['best_valid_loss']:.4f})", flush=True)


if __name__ == "__main__":
    main()
