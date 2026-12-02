# Precomputed Benchmark Outputs & Figure Data

Every figure and table in the main manuscript and Supplementary Information is backed by machine-readable JSON and CSV files in this directory.

## Mapping from Paper Figures & Tables to Files

| Paper Item | Description | Data Files |
| :--- | :--- | :--- |
| **Fig. 2a–b** | Positional reconstruction error rates (Microsoft 110 nt & wet-lab RS 176 nt) | `benchmarks/exp_a_positional.json`, `benchmarks/fig2a_ms_nanopore_110_positional_error.csv`, `benchmarks/fig2b_real_rs_176_positional_error.csv`, `benchmarks/fig2_positional_error_summary.csv` |
| **Fig. 3a–c** | Anchor length (`\|A\|`) & search-window half-width (`Δw`) sweeps | `benchmarks/exp_b_design.json`, `benchmarks/fig3a_anchor_length_sweep.csv`, `benchmarks/fig3bc_window_width_sweep.csv`, `benchmarks/fig3_drift_summary.csv` |
| **Table 1** | 5-algorithm × 5-dataset positional accuracy, exact recovery & single-threaded runtime | `benchmarks/exp_c_cross_dataset.json` |
| **Fig. 4a–b, Table 2** | Wet-lab RS end-to-end retrieval (original ~9.55% & 5.41%-matched) | `benchmarks/fig4_wetlab_rs_summary.csv`, `benchmarks/fig4_wetlab_rs_paired_runs.csv`, `end_to_end/real_rs_{bbs,ensemble}/`, `end_to_end/real_matched_rs_{bbs,ensemble}/` |
| **Fig. 5a–b, Table 2, Table S6** | Simulated `Seq2seqRNN-176` RS & IRA LDPC end-to-end retrieval | `benchmarks/fig5_nn_rs_ldpc_summary.csv`, `benchmarks/fig5_nn_rs_ldpc_paired_runs.csv`, `end_to_end/{rs,ldpc}_nn_{bbs,ensemble,nwa}/` |
| **Fig. 6a–c, Table S8** | Multi-block scaling (`N = 255` to `10,200` strands, 336 kB NASA Artemis II) | `benchmarks/artemis_scaling_results.json`, `benchmarks/fig6_artemis_scaling_summary.csv`, `benchmarks/fig6_artemis_scaling_paired_runs.csv` |
| **Table S1, Fig. S1** | `Seq2seqRNN-176` held-out validation | `../simulator/checkpoints/seq2seq_rnn_176/validation_report.json` |
| **Table S2, Section S3** | 16.15M-read alignment audit & 5.41% `(S,I,D)` matching quotas | `wetlab_audit/error_rate_breakdown.csv`, `wetlab_audit/matching_plan.json` |
| **Table S4, Fig. S2** | Wet-lab LDPC coset-replay (5.41%-matched & ~1.27% original) | `end_to_end/real_matched_ldpc_coset_{bbs,ensemble}/`, `end_to_end/real_ldpc_coset_{bbs,ensemble}/` |
| **Table S5** | Single 8-nt vs. two 4-nt anchor ablation (`1×8 nt` vs. `2×4 nt`) | `benchmarks/exp_d_multi_anchor.json` |
| **Table S7** | Complete per-run paired coverages across all 14 ten-run suites | `end_to_end/all_suites_summary.json` and each suite's `per_run.csv` |
