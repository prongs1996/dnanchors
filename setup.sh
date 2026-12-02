#!/usr/bin/env bash
# One-command native engine build script (C++ Levenshtein clusterer + Rust BBS).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/2] Building C++ Levenshtein/LSH clustering binary..."
mkdir -p "$REPO_ROOT/build"
g++ -O3 \
  -I"$REPO_ROOT/third_party/clustering/includes" \
  "$REPO_ROOT/third_party/clustering/src/parallel_clustering.cpp" \
  "$REPO_ROOT/third_party/clustering/src/configparser.cpp" \
  "$REPO_ROOT/third_party/clustering/src/_editdistance.cpp" \
  -o "$REPO_ROOT/build/parallel_clustering" \
  -lpthread
echo "      -> Built: $REPO_ROOT/build/parallel_clustering"

echo "[2/2] Building deterministic Rust BBS binary..."
if command -v cargo >/dev/null 2>&1; then
  (cd "$REPO_ROOT/third_party/bbs" && cargo build --release)
  echo "      -> Built: $REPO_ROOT/third_party/bbs/target/release/bbs"
else
  echo "WARNING: Rust/cargo not found on PATH. Install Rust (https://rustup.rs) to build BBS."
  echo "         All BMA, DBMA, POA, and Ensemble experiments still work without Rust."
fi

echo "Setup complete! Run 'python experiments/test_pipeline.py' to verify."
