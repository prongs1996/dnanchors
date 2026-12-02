# Third-Party Components

This directory contains minimal source code for the native clustering and trace-reconstruction engines used in our experiments. Build them with `./setup.sh` from the repository root.

1. **`clustering/`** — Seeded C++ locality-sensitive hashing (LSH) & Levenshtein clustering engine from the [DNA Storage Toolkit](https://github.com/dna-storage-toolkit) (Sharma *et al.*, *ISPASS 2024*; based on Rashtchian *et al.*, *NeurIPS 2017*). Compiled to `build/parallel_clustering` via `g++ -O3 ... -lpthread`.
2. **`reconstruction/`** — Core Python BMA, DBMA, and global POA (`spoa`) trace reconstruction routines from the DNA Storage Toolkit (`recon.py`).
3. **`bbs/`** — Deterministic Rust implementation of Bidirectional Beam Search (Gu *et al.*, *iScience 2025*), including three reproducibility patches documented in `bbs/reproducibility.patch` and `bbs/source_origin.json`:
   - Lexicographically smallest tie-breaking among equal-score consensus paths.
   - Order-independent confidence summation.
   - Safe `u64` $k$-mer bitmask at $k = 64$.
   Compiled to `third_party/bbs/target/release/bbs` via `cargo build --release`. See `bbs/LICENSE` for upstream license terms.
