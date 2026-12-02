# DNAnchors: Mid-strand anchors reduce sequencing coverage in DNA data storage without sacrificing density

Official code, models, extracted wet-lab read datasets, and benchmark outputs for:

> **Mid-strand anchors reduce sequencing coverage in DNA data storage without sacrificing density**
> Puru Sharma\*, Gary Goh Yipeng, Bin Gao, Zhangyuan Lin, Deepak Sharma, and Weng-Fai Wong
> *National University of Singapore* (`puru@u.nus.edu`)

---

## Overview

In insertion- and deletion-prone DNA sequencing channels (such as Oxford Nanopore), unresolved indels during trace reconstruction shift downstream nucleotide coordinates and turn local errors into bursts of symbol errors for outer error-correcting codes (ECCs). **DNAnchors** reallocates a small fraction of existing outer ECC redundancy to embed a fixed eight-nucleotide prefix–suffix-disjoint synchronization motif (**`CTCTGGAA`**) at the centre of every DNA strand—preserving both total synthesized nucleotides and storage density.

Locating the anchor inside noisy reads partitions each cluster into two independent half-length reconstruction subproblems without modifying the underlying consensus algorithm (compatible with BMA, DBMA, POA, Ensemble, and Bidirectional Beam Search) or the outer ECC (Reed–Solomon and long-block systematic IRA LDPC).

### Key Reproduced Results (Equal Synthesis Budget: 255 × 216 nt = 55,080 nt)

| Evaluation | Outer ECC | Method | Without Anchors (50 parity) | With Anchors (40 parity + 8 nt) | Reduction | 95% Bootstrap CI | Anchor Wins |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Wet-lab Nanopore (~9.55% edit)** | RS | BBS | `17.30 ± 1.16×` | `13.20 ± 0.63×` | **−23.7%** | `[3.5, 4.6]×` | `10/10` |
| **Wet-lab Nanopore (~9.55% edit)** | RS | Ensemble | `28.10 ± 3.00×` | `17.00 ± 1.05×` | **−39.5%** | `[9.3, 13.0]×` | `10/10` |
| **Error-matched wet-lab (5.41%)** | RS | BBS | `12.20 ± 0.63×` | `9.80 ± 0.79×` | **−19.7%** | `[1.7, 3.2]×` | `10/10` |
| **Error-matched wet-lab (5.41%)** | RS | Ensemble | `14.10 ± 0.99×` | `11.20 ± 0.92×` | **−20.6%** | `[2.3, 3.5]×` | `10/10` |
| **Simulated `Seq2seqRNN-176` (5.73%)** | RS | BBS | `10.40 ± 1.07×` | `7.70 ± 0.67×` | **−26.0%** | `[1.9, 3.5]×` | `10/10` |
| **Simulated `Seq2seqRNN-176` (5.73%)** | RS | Ensemble | `13.30 ± 1.42×` | `9.00 ± 0.82×` | **−32.3%** | `[3.5, 5.4]×` | `10/10` |
| **Simulated `Seq2seqRNN-176` (5.73%)** | IRA LDPC | BBS | `11.40 ± 0.70×` | `9.00 ± 0.94×` | **−21.1%** | `[1.5, 3.1]×` | `9/10` |
| **Simulated `Seq2seqRNN-176` (5.73%)** | IRA LDPC | Ensemble | `16.20 ± 2.74×` | `12.00 ± 1.56×` | **−25.9%** | `[2.6, 6.2]×` | `10/10` |
| **Multi-block scaling (10,200 strands, 336 kB)** | RS | BBS / Ensemble | `10.0×` / `16.2×` | `8.4×` / `10.8×` | **−16.0% / −33.3%** | — | `5/5` each |

---

## Repository Structure

```text
dnanchors/
├── setup.sh                  # Builds the C++ Levenshtein clusterer & deterministic Rust BBS binary
├── requirements.txt          # Python dependencies
├── src/                      # Core modular codecs, anchor splitting, reconstruction, simulator wrapper
├── third_party/              # Minimal source for C++ LSH clusterer, BMA/DBMA/POA, and Rust BBS
├── simulator/                # Seq2seqRNN-176 training/validation code & validated 1.8 MB checkpoint
├── experiments/              # Runnable scripts for every wet-lab, simulated, and scaling experiment
├── data/                     # Input files, reference sequences, and exact packaged wet-lab read sets
└── results/                  # Precomputed JSON & CSV benchmark outputs for every figure and table
```

Each subdirectory contains its own `README.md` with detailed documentation:
- [`experiments/README.md`](experiments/README.md) — Exact commands to reproduce every figure and table
- [`data/README.md`](data/README.md) — Dataset provenance, SHA-256 checksums, and third-party dataset links
- [`simulator/README.md`](simulator/README.md) — `Seq2seqRNN-176` training, validation, and checkpoint details
- [`results/README.md`](results/README.md) — Mapping from every paper figure/table to its CSV/JSON outputs
- [`third_party/README.md`](third_party/README.md) — Attribution and build details for native engines

---

## Quick Start

### 1. Environment setup

Requirements: Linux (x86_64), Python 3.10+, `g++` (C++17 with pthreads), and optionally Rust/Cargo (for BBS) and a CUDA GPU (for faster `Seq2seqRNN-176` inference; CPU fallback works automatically).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Compile C++ Levenshtein/LSH clusterer and deterministic Rust BBS binary
./setup.sh
```

### 2. Verify installation (~10 seconds)

```bash
python experiments/test_pipeline.py
```

This checks the SHA-256 digests of `baba_smol.jpg` and the `Seq2seqRNN-176` checkpoint, verifies clean encoding/decoding for both Reed–Solomon and long-block systematic IRA LDPC (including 20 simultaneous strand erasures), validates exact and noisy `CTCTGGAA` anchor localization, generates a test batch of neural simulated reads, and verifies the compiled native binaries.

---

## Reproducing Paper Figures & Tables

All commands below write fresh outputs into `outputs/` (ignored by git) without touching the precomputed reference outputs in `results/`.

### Wet-lab Oxford Nanopore retrieval (Fig. 4, Table 2, Table S4, Fig. S2)

Exact ordered read subsets for all 10 paired trials are packaged right inside `data/wetlab_reads/` so every wet-lab suite reproduces bit-for-bit out of the box:

```bash
# Main-paper original real Nanopore RS pools (~9.55% edit rate; Fig. 4a, Table 2)
python experiments/run_wetlab.py --codec rs --dataset original --algorithm bbs      --output outputs/real_rs_bbs
python experiments/run_wetlab.py --codec rs --dataset original --algorithm ensemble --output outputs/real_rs_ensemble

# Main-paper 5.41%-matched real Nanopore RS pools (Fig. 4b, Table 2)
python experiments/run_wetlab.py --codec rs --dataset matched  --algorithm bbs      --output outputs/real_matched_rs_bbs
python experiments/run_wetlab.py --codec rs --dataset matched  --algorithm ensemble --output outputs/real_matched_rs_ensemble

# Supplementary real wet-lab LDPC coset-replay (Section S4, Table S4, Fig. S2)
python experiments/run_wetlab.py --codec ldpc --dataset matched  --algorithm bbs      --output outputs/real_matched_ldpc_bbs
python experiments/run_wetlab.py --codec ldpc --dataset matched  --algorithm ensemble --output outputs/real_matched_ldpc_ensemble
python experiments/run_wetlab.py --codec ldpc --dataset original --algorithm bbs      --output outputs/real_ldpc_bbs
python experiments/run_wetlab.py --codec ldpc --dataset original --algorithm ensemble --output outputs/real_ldpc_ensemble
```

### Simulated RS & long-block IRA LDPC retrieval (Fig. 5, Table 2, Table S6)

```bash
# Reed-Solomon on Seq2seqRNN-176 (Fig. 5a, Table 2, Table S6)
python experiments/run_rs_nn.py   --algorithm bbs      --output outputs/rs_nn_bbs
python experiments/run_rs_nn.py   --algorithm ensemble --output outputs/rs_nn_ensemble
python experiments/run_rs_nn.py   --algorithm nwa      --output outputs/rs_nn_nwa

# Long-block systematic IRA LDPC on Seq2seqRNN-176 (Fig. 5b, Table 2, Table S6)
python experiments/run_ldpc_nn.py --algorithm bbs      --output outputs/ldpc_nn_bbs
python experiments/run_ldpc_nn.py --algorithm ensemble --output outputs/ldpc_nn_ensemble
python experiments/run_ldpc_nn.py --algorithm nwa      --output outputs/ldpc_nn_nwa
```

### Cluster-level benchmarks (Figs. 2–3, Table 1, Table S5)

```bash
# Runs our wet-lab RS + Seq2seqRNN-176 benchmarks out of the box
python experiments/run_cluster_benchmarks.py --output-dir outputs/benchmarks

# Optionally add the 3 third-party published nanopore datasets (see data/README.md):
python experiments/run_cluster_benchmarks.py --output-dir outputs/benchmarks \
  --ms-dir /path/to/microsoft_nanopore \
  --chandak-dir /path/to/chandak_nanopore \
  --dnaformer-file /path/to/BinnedNanoporeFirstFlowcell.txt
```

### Multi-block pool-size scaling up to 10,200 strands (Fig. 6, Table S8)

```bash
python experiments/run_artemis_scaling.py --output outputs/artemis_scaling_results.json --threads 32
```

### Regenerating figures directly from `results/`

```bash
python experiments/make_figures.py --output-dir outputs/figures
```

---

## Data Availability & Checksums

- All packaged inputs, 216-nt and 176-nt reference strands, exact 10-run wet-lab read sets, and precomputed CSV/JSON benchmark outputs are included in `data/` and `results/`. Verify integrity with:
  ```bash
  (cd data && sha256sum -c checksums.sha256)
  ```
- Raw Oxford Nanopore FASTQ files (~14M RS records and ~42.8M LDPC records) exceed GitHub repository size limits and are available from the corresponding author (`puru@u.nus.edu`) on reasonable request. Extraction scripts (`src/extract_payload_rs.py`, `src/extract_payload_ldpc.py`) are included for rebuilding payload TSVs from raw FASTQ files.

## License

Released under the [MIT License](LICENSE). Third-party components under `third_party/` retain their respective upstream licenses (see [`third_party/README.md`](third_party/README.md)).
