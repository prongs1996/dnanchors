# Datasets & Data Provenance

All files in this directory are integrity-checked via [`checksums.sha256`](checksums.sha256):

```bash
(cd data && sha256sum -c checksums.sha256)
```

## 1. Input Payloads (`data/inputs/`)

| File | Size | SHA-256 | Used In |
| :--- | ---: | :--- | :--- |
| `baba_smol.jpg` | 8,815 B | `db94b3a51630529cbbd20d8a2e2bef652b6d2390463eaada1668aae47c72cb0e` | Figs. 1, 4, 5, S2; Tables 2, S4, S6, S7 |
| `artemis2_home_in_distance.jpg` | 336,000 B | `375a415b34196d4c9f113521d1275fb6ac89fdc194990e0ad8c5811bf6fe3d4d` | Fig. 6, Table S8 (NASA public domain: `art002e020922`, Credit: NASA) |

## 2. Physical Reference Strands (`data/references/`)

- `rs_without_anchors_216nt.txt`: 255 synthesized RS(255,205) strands (20 nt fwd primer + 176 nt payload + 20 nt rev primer).
- `rs_with_anchors_216nt.txt`: 255 synthesized RS(255,215) strands with `CTCTGGAA` embedded at payload offset 84 (216 nt total).
- `ldpc_without_anchors_176nt.txt`: 255 physical LDPC payload reference strands without anchors (176 nt).
- `ldpc_with_anchors_176nt.txt`: 255 physical LDPC payload reference strands with `CTCTGGAA` at offset 84 (176 nt).
- `primers_and_anchor.json`: Machine-readable primer pairs and anchor coordinates (Supplementary Table S3).

## 3. Packaged Wet-Lab Oxford Nanopore Read Sets (`data/wetlab_reads/`)

To keep this repository compact and well within GitHub file-size guidelines while preserving **bit-for-bit reproducibility** of all wet-lab experiments, `data/wetlab_reads/` stores the exact gzipped extracted payload read prefixes drawn across all 10 paired seeds (`seed_r = 20262140 + 1000*(r - 1)`, `r = 1..10`):

| File | Experimental Condition | Packaged Depth | Used In |
| :--- | :--- | :---: | :--- |
| `rs_original_{without,with}-anchors_10runs.jsonl.gz` | Original physical RS Nanopore pools (~9.55% edit) | `40×` / run | Fig. 4a, Table 2, Table S7 |
| `rs_matched_{without,with}-anchors_10runs.jsonl.gz` | 5.41%-matched physical RS Nanopore pools | `25×` / run | Fig. 4b, Table 2, Table S7 |
| `ldpc_original_{without,with}-anchors_10runs.jsonl.gz` | Original physical LDPC Nanopore pools (~1.27% edit) | `15×` / run | Section S4, Table S4, Fig. S2 |
| `ldpc_matched_{without,with}-anchors_10runs.jsonl.gz` | 5.41%-matched physical LDPC Nanopore pools | `25×` / run | Section S4, Table S4, Fig. S2 |
| `rs_positional_clusters_3draws.json.gz` | 3 random draws × 255 strands × 10 reads/strand (RS) | `10×` × 3 draws | Fig. 2b, Fig. 3b–c, Table 1 |

Full raw Oxford Nanopore FASTQ archives (14.0M RS records and 42.8M LDPC records) are available from the corresponding author (`puru@u.nus.edu`) on reasonable request. Primer demultiplexing and payload extraction scripts are provided in `src/extract_payload_rs.py` and `src/extract_payload_ldpc.py`.

## 4. Third-Party Published Nanopore Benchmarks (Optional for Table 1 & Fig. 2a)

We do not redistribute third-party datasets in this repository. To re-run the third-party rows of Table 1 and Fig. 2a, obtain them directly from their original publications:

1. **Microsoft Nanopore Dataset (110 nt)** — Srinivasavaradhan *et al.*, *ISIT 2021* (`Centers.txt` and `Clusters.txt`, [Microsoft Trellis BMA repository](https://github.com/microsoft/TrellisBMA)).
2. **Chandak et al. Nanopore Dataset (108 nt)** — Chandak *et al.*, *ICASSP 2020* (`Centers_chandak.txt` and `Clusters_chandak.txt`).
3. **DNAformer Nanopore Dataset (140 nt)** — Bar-Lev *et al.*, *Nature Machine Intelligence 2025* (`BinnedNanoporeFirstFlowcell.txt`, [DNAformer repository](https://github.com/itaiorr/DNAformer)).
