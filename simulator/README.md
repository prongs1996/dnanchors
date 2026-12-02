# Neural Sequencing Error Simulator (`Seq2seqRNN-176`)

This directory contains the architecture, training/validation scripts, and the validated epoch-24 checkpoint for **`Seq2seqRNN-176`** (Supplementary Section S1, Table S1, Fig. S1).

## Pretrained Checkpoint Included

- **Path**: `checkpoints/seq2seq_rnn_176/checkpoint.pth` (`1.8 MB`)
- **SHA-256**: `38338ae9fcf99807da0a3d8abcd6ec92ae8af2fe57720c8b95e5abb075820629`
- **Architecture**: 1-layer bidirectional GRU encoder + 1-layer additive-attention GRU decoder (`vocab_size = 8`, `hidden_size = 128`, `463,752` parameters).
- **Held-out validation** (12,000 spliced 176-nt real nanopore test reads & 1,000 cluster-disjoint test clusters):
  - Total per-nucleotide edit rate: `5.730%` simulated vs. `5.717%` real (`1.746%` S / `1.856%` I / `2.128%` D)
  - Read length: `175.52 ± 3.40 nt` simulated vs. `175.41 ± 2.89 nt` real
  - Mean absolute positional edit-rate difference across all 176 coordinates: `0.265%`
  - Downstream DBMA positional error difference: `0.0109` (`5×`) and `0.0063` (`10×`)

Full training logs and metrics are recorded in `checkpoints/seq2seq_rnn_176/training_summary.json` and `checkpoints/seq2seq_rnn_176/validation_report.json`.

## Retraining from Scratch (Optional)

If you have downloaded the 110-nt Microsoft Nanopore dataset (`Centers.txt`, `Clusters.txt`; Srinivasavaradhan *et al.*, ISIT 2021):

```bash
cd simulator
python prepare_ms_nano_176.py --help
python train_s2s_176.py --help
python eval_s2s_176.py --help
```

Training takes ~25 minutes for 30 epochs on a single modern GPU (batch size 512, AdamW, `lr = 1e-3`, `weight_decay = 1e-3`).
