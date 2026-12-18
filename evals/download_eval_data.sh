#!/usr/bin/env bash
# Download EManual dataset files for Phase 0 retrieval eval.
# Creates eval_data/ one level above the mimamsa/ project root.
set -e

BASE="$(cd "$(dirname "$0")/../.." && pwd)/eval_data"
mkdir -p "$BASE"

REPO="https://raw.githubusercontent.com/abhi1nandy2/EMNLP-2021-Findings/main/data"

echo "Downloading EManual dataset to $BASE ..."
curl -sL "$REPO/s10_manual_corpus.json"              -o "$BASE/s10_manual_corpus.json"
curl -sL "$REPO/smart_tv_remote_manual_corpus.json"  -o "$BASE/smart_tv_manual_corpus.json"
curl -sL "$REPO/s10_50_questions.csv"                -o "$BASE/s10_qa.csv"
curl -sL "$REPO/smart_tv_remote_50_questions.csv"    -o "$BASE/smart_tv_qa.csv"
echo "Done. Files:"
ls -lh "$BASE"
