# Core Source Modules (`src/`)

- `codec.py` — Reed–Solomon `RS(255, 205)` (without anchors) and `RS(255, 215)` + `CTCTGGAA` (with anchors) encoder/decoder with explicit erasure support.
- `ldpc_ira_codec.py` & `ldpc_math.py` — Full-rank long-block systematic irregular repeat–accumulate (IRA) LDPC codec (`H = [H_1 | H_2]`) with round-robin strand striping and serial product–sum belief propagation.
- `pipeline_utils.py` — C++ Levenshtein/LSH clusterer build/config helpers, cluster selection, Hungarian minimum-cost rectangular strand-index assignment, and BMA/DBMA/POA core wrappers.
- `reconstruction.py` — Mid-strand anchor localization (`CTCTGGAA` exact fast path + Levenshtein `<= 3` edits within `Δw = ±24`) and deterministic parallel worker-pool reconstruction.
- `bbs_adapter.py` — Batched runner for the deterministic Rust Bidirectional Beam Search (BBS) binary with explicit erasure handling on invalid outputs.
- `nn_simulator.py` — Deterministic GPU/CPU inference wrapper for `Seq2seqRNN-176`.
- `matched_sampling.py` — Stratified joint `(S, I, D)` error-rate-matched read sampler (used when running against full raw read pools).
- `report_nn.py` — Paired bootstrap 95% confidence intervals (10,000 resamples), W/T/L counts, and CSV/JSON summary aggregation.
- `extract_payload_rs.py` & `extract_payload_ldpc.py` — Primer demultiplexing, orientation normalization, and payload trimming from raw Oxford Nanopore FASTQ files.
