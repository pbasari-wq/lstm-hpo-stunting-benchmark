#!/usr/bin/env bash
# Builds a flat working directory in which every script runs as written.
# Usage: ./setup_workdir.sh /path/to/dataset_v2_a.npz   (the dataset is available on request; see README)
set -euo pipefail
W=work; mkdir -p "$W/hasil" "$W/figures"
cp src/*.py "$W"/
cp results/exhaustive_map/peta_ruang.csv results/independent_search/sim_search.json results/predictions/konfigurasi_a.json "$W"/
for f in A_seragam B_ablasi C_partisi; do gunzip -c "results/predictions/$f.jsonl.gz" > "$W/hasil/$f.jsonl"; done
if [ "${1:-}" != "" ]; then cp "$1" "$W/dataset_v2_a.npz"; fi
echo "Working directory ready: $W"
