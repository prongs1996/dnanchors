#!/usr/bin/env python3
"""Fast end-to-end verification of codecs, anchor localization, Seq2seqRNN-176, and native binaries."""
from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from codec import decode as rs_decode
from ldpc_ira_codec import ANCHOR, ANCHOR_POS, decode_strands, encode_strands
from nn_simulator import DEFAULT_MODEL_DIR, DEFAULT_NN_DIR, generate_noisy_pool, sha256_file
from pipeline_utils import CLUSTER_BINARY, build_clustering_binary
from reconstruction import split_anchor

EXPECTED_IMG_SHA256 = "db94b3a51630529cbbd20d8a2e2bef652b6d2390463eaada1668aae47c72cb0e"
EXPECTED_CKPT_SHA256 = "38338ae9fcf99807da0a3d8abcd6ec92ae8af2fe57720c8b95e5abb075820629"


def main() -> None:
    print("[1/5] Checking input image & physical RS references...")
    img = (REPO_ROOT / "data/inputs/baba_smol.jpg").read_bytes()
    assert len(img) == 8815
    assert hashlib.sha256(img).hexdigest() == EXPECTED_IMG_SHA256
    for variant, fname in [
        ("without-anchors", "rs_without_anchors_216nt.txt"),
        ("with-anchors", "rs_with_anchors_216nt.txt"),
    ]:
        anchored = variant == "with-anchors"
        refs = [
            ln.strip()[20:-20]
            for ln in (REPO_ROOT / "data/references" / fname).read_text(encoding="ascii").splitlines()
            if ln.strip()
        ]
        assert len(refs) == 255 and {len(s) for s in refs} == {176}
        if anchored:
            assert all(s[ANCHOR_POS : ANCHOR_POS + 8] == ANCHOR for s in refs)
            codec_strands = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in refs]
        else:
            codec_strands = refs
        dec, _ = rs_decode(codec_strands, "rs", anchored)
        assert dec == img, f"RS roundtrip failed for {variant}"
    print("      OK: RS(255,205) & RS(255,215)+anchor clean decode verified.")

    print("[2/5] Checking full-rank long-block systematic IRA LDPC codec...")
    for anchored in (False, True):
        strands = encode_strands(img, anchored, seed=42, col_weight=4)
        codec_strands = [s[:ANCHOR_POS] + s[ANCHOR_POS + 8 :] for s in strands] if anchored else strands
        dec, st = decode_strands(codec_strands, anchored, seed=42, col_weight=4)
        assert dec == img and st["initial_syndrome_weight"] == 0
        # 20 simultaneous erased strands
        dec_e, st_e = decode_strands(codec_strands[20:], anchored, seed=42, col_weight=4)
        assert dec_e == img and st_e["erasures"] == 20 and st_e["converged"]
    print("      OK: IRA LDPC clean decode + 20-erasure recovery verified.")

    print("[3/5] Checking mid-strand anchor localization (exact + 1-edit noisy)...")
    rng = random.Random(7)
    s_anc = encode_strands(img, True, seed=42)[0]
    sp = split_anchor(s_anc)
    assert sp is not None and sp[2] == ANCHOR_POS and sp[3] == 0
    # Mutate 1 base inside anchor and shift left half by 1 deletion
    noisy = s_anc[:30] + s_anc[31:86] + ("A" if s_anc[86] != "A" else "C") + s_anc[87:]
    sp_n = split_anchor(noisy)
    assert sp_n is not None and sp_n[2] == ANCHOR_POS - 1 and sp_n[3] == 1
    print("      OK: Exact & edit-tolerant CTCTGGAA anchor localization verified.")

    print("[4/5] Checking Seq2seqRNN-176 checkpoint & tiny 10-strand read generation...")
    ckpt = DEFAULT_MODEL_DIR / "checkpoint.pth"
    assert sha256_file(ckpt) == EXPECTED_CKPT_SHA256
    reads, meta = generate_noisy_pool(
        [s_anc] * 4,
        coverage=3,
        noise_seed=123,
        shuffle_seed=124,
        nn_dir=DEFAULT_NN_DIR,
        model_dir=DEFAULT_MODEL_DIR,
        device="cuda",
        audit_sample=12,
    )
    assert len(reads) == 12
    print(
        f"      OK: Seq2seqRNN-176 loaded ({meta['device']}), "
        f"mean_len={meta['pool_audit']['mean_len']:.1f} nt, edit={meta['pool_audit']['total_pct']:.2f}%."
    )

    print("[5/5] Checking native binaries (C++ clusterer & Rust BBS)...")
    build_clustering_binary()
    assert CLUSTER_BINARY.is_file()
    bbs_bin = REPO_ROOT / "third_party/bbs/target/release/bbs"
    if bbs_bin.is_file():
        print(f"      OK: Both {CLUSTER_BINARY.name} and BBS binary are built and ready.")
    else:
        print(
            f"      OK: {CLUSTER_BINARY.name} built. Note: Rust BBS not yet built "
            "(run `./setup.sh` if Rust/cargo is installed)."
        )

    print("\nALL SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
