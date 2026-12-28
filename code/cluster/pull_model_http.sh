#!/bin/bash
# Pull a model directory from another node's temporary LAN HTTP share and verify it against its SHA256 manifest.
# Serving side (one node): stage symlinks + SHA256SUMS in a dir, then
#   timeout 3600 python3 -m http.server <port> --bind <100G-NIC-IP> --directory <stage-dir>
# Usage: pull_model_http.sh <url> <dest_dir> [log_dir]
set -e
U=$1; D=$2; L=${3:-/home/lhy/branching/ab}
mkdir -p "$D"; cd "$D"
wget -q -O SHA256SUMS.tmp "$U/SHA256SUMS"
for f in $(awk '{print $2}' SHA256SUMS.tmp); do wget -q -c -O "$f" "$U/$f"; done
if nice -n 19 sha256sum -c SHA256SUMS.tmp > "$L/pull_model.verify" 2>&1; then echo "DONE verified $(date +%T)"; else echo "FAIL checksum $(date +%T)"; fi
mv SHA256SUMS.tmp "../$(basename "$D").SHA256SUMS"
