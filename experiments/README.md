# Reproducing All Experiments

Every script in this directory is self-contained, uses deterministic paired seeds across the *without-anchors* and *with-anchors* configurations, and writes outputs to a user-specified directory (recommended: `outputs/`).

## 1. Fast Smoke Test (~10 seconds)

```bash
python experiments/test_pipeline.py
```

Verifies:
1. Input image (`data/inputs/baba_smol.jpg`, 8,815 bytes) and physical RS reference strands clean decode.
2. Long-block systematic IRA LDPC encoding, clean decoding, and 20-strand simultaneous erasure recovery.
3. Exact and edit-tolerant (`<= 3` edits, `Δw = ±24`) localization of `CTCTGGAA`.
4. `Seq2seqRNN-176` epoch-24 checkpoint SHA-256 and inference.
5. Availability of compiled native binaries (`build/parallel_clustering` and `third_party/bbs/target/release/bbs`).

---

## 2. Wet-Lab Nanopore End-to-End Experiments (`run_wetlab.py`)

By default, `run_wetlab.py` reads the exact packaged 10-run Nanopore payload read sets in `data/wetlab_reads/*.jsonl.gz` (matching `seed_r = 20262140 + 1000*(r - 1)` for `r = 1..10`).

| Paper Location | Command | Approx. Runtime (8 CPUs) |
| :--- | :--- | :---: |
| Fig. 4a, Table 2 (RS orig., BBS) | `python experiments/run_wetlab.py --codec rs --dataset original --algorithm bbs --output outputs/real_rs_bbs` | ~3 min |
| Fig. 4a, Table 2 (RS orig., Ensemble) | `python experiments/run_wetlab.py --codec rs --dataset original --algorithm ensemble --output outputs/real_rs_ensemble` | ~12 min |
| Fig. 4b, Table 2 (RS 5.41%, BBS) | `python experiments/run_wetlab.py --codec rs --dataset matched --algorithm bbs --output outputs/real_matched_rs_bbs` | ~2 min |
| Fig. 4b, Table 2 (RS 5.41%, Ensemble) | `python experiments/run_wetlab.py --codec rs --dataset matched --algorithm ensemble --output outputs/real_matched_rs_ensemble` | ~6 min |
| Section S4, Table S4, Fig. S2 (LDPC 5.41%, BBS) | `python experiments/run_wetlab.py --codec ldpc --dataset matched --algorithm bbs --output outputs/real_matched_ldpc_bbs` | ~2 min |
| Section S4, Table S4, Fig. S2 (LDPC 5.41%, Ens.) | `python experiments/run_wetlab.py --codec ldpc --dataset matched --algorithm ensemble --output outputs/real_matched_ldpc_ensemble` | ~6 min |
| Section S4, Table S4, Fig. S2 (LDPC ~1.27%, BBS) | `python experiments/run_wetlab.py --codec ldpc --dataset original --algorithm bbs --output outputs/real_ldpc_bbs` | ~1 min |
| Section S4, Table S4, Fig. S2 (LDPC ~1.27%, Ens.) | `python experiments/run_wetlab.py --codec ldpc --dataset original --algorithm ensemble --output outputs/real_ldpc_ensemble` | ~2 min |

*Tip:* Pass `--runs 1` for a quick single-seed check (~15–60 seconds). Pass `--cache-root` or `--matched-root` if running against full raw extracted TSV caches.

---

## 3. Simulated Neural Wet-Lab End-to-End Experiments (`run_rs_nn.py`, `run_ldpc_nn.py`)

Both scripts automatically load `simulator/checkpoints/seq2seq_rnn_176/checkpoint.pth` (using CUDA if available, otherwise CPU; pass `--device cpu` to force CPU).

```bash
# Fig. 5a, Table 2 (Reed-Solomon on Seq2seqRNN-176)
python experiments/run_rs_nn.py --algorithm bbs      --output outputs/rs_nn_bbs
python experiments/run_rs_nn.py --algorithm ensemble --output outputs/rs_nn_ensemble

# Fig. 5b, Table 2 (Long-block systematic IRA LDPC on Seq2seqRNN-176)
python experiments/run_ldpc_nn.py --algorithm bbs      --output outputs/ldpc_nn_bbs
python experiments/run_ldpc_nn.py --algorithm ensemble --output outputs/ldpc_nn_ensemble

# Supplementary Table S6 (Standalone POA/NWA)
python experiments/run_rs_nn.py   --algorithm nwa --output outputs/rs_nn_nwa
python experiments/run_ldpc_nn.py --algorithm nwa --output outputs/ldpc_nn_nwa
```

---

## 4. Positional Error, Anchor Design & Cross-Dataset Benchmarks (`run_cluster_benchmarks.py`)

Reproduces Fig. 2b, Fig. 3a–c, and the wet-lab RS / `Seq2seqRNN-176` rows of Table 1 directly from packaged data:

```bash
python experiments/run_cluster_benchmarks.py --output-dir outputs/benchmarks
```

To include the three external published nanopore datasets (Fig. 2a and the Microsoft/Chandak/DNAformer rows of Table 1), download them per [`data/README.md`](../data/README.md) and pass:

```bash
python experiments/run_cluster_benchmarks.py --output-dir outputs/benchmarks \
  --ms-dir /path/to/clustered-nanopore-reads-dataset \
  --chandak-dir /path/to/chandak \
  --dnaformer-file /path/to/BinnedNanoporeFirstFlowcell.txt
```

---

## 5. Multi-Block Scaling up to 10,200 Strands (`run_artemis_scaling.py`)

Encodes the 336,000-byte NASA Artemis II photograph (*Home in the Distance*, `data/inputs/artemis2_home_in_distance.jpg`) across 1, 8, 20, and 40 blocks (`N = 255, 2,040, 5,100, 10,200` strands) with 5 paired seeds:

```bash
python experiments/run_artemis_scaling.py --output outputs/artemis_scaling_results.json --threads 32
```

For a fast subset run (e.g., 1 seed on `N = 255` and `N = 2,040`):

```bash
python experiments/run_artemis_scaling.py --blocks 1 8 --runs 1 --output outputs/artemis_quick.json
```

---

## 6. Regenerating Figures (`make_figures.py`)

```bash
python experiments/make_figures.py --output-dir outputs/figures
```
