#!/usr/bin/env bash
# Frozen source corpus for the swe_loop workload (class 1): pure-Python packages of the CPython 3.10 standard library
# (no test suites, no lib2to3 fixtures, no idlelib/tkinter GUI code), copied once and distributed so every node sees
# byte-identical files. Output: /home/lhy/branching/data/code_corpus + SHA256 manifest.
set -euo pipefail
SRC=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])')
OUT=/home/lhy/branching/data/code_corpus
rm -rf "$OUT"; mkdir -p "$OUT"
for d in "$SRC"/*/; do
  n=$(basename "$d")
  case $n in test|tests|lib2to3|idlelib|tkinter|turtledemo|site-packages|dist-packages|__pycache__|config-*|ensurepip|venv) continue ;; esac
  [ -n "$(find "$d" -name '*.py' -print -quit)" ] || continue
  mkdir -p "$OUT/$n"
  (cd "$d" && find . -name '*.py' -not -path '*/test*' -not -path '*__pycache__*' | cpio -pdm --quiet "$OUT/$n")
done
(cd "$OUT" && find . -name '*.py' | sort | xargs sha256sum > ../code_corpus.SHA256SUMS)
echo "python $(python3 -V 2>&1) from $SRC: $(ls "$OUT" | wc -l) packages, $(find "$OUT" -name '*.py' | wc -l) files, $(du -sh "$OUT" | cut -f1)"
