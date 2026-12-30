#!/usr/bin/env bash
# Re-runs every experiment (E1 to E18c) from scratch, in dependency order, then every analysis and every figure.
#
#   GNNREL_ARXIV_DIR=/path/to/unzipped/ogbn-arxiv \
#   PRODUCTS_ZIP=/path/to/ogbn_products.zip \
#   PRODUCTS_CACHE=/path/to/empty/cache_dir \
#   bash experiments/reproduce_all.sh
#
# Each stage is skipped when its marker file in $STAGES exists, so an interrupted run resumes at the first
# unfinished stage (the scripts themselves are also resumable row by row). Delete $STAGES to start over.
# Needs about 3 GB of free disk for the ogbn-products cache, a few hundred MB for results and logits, and 8 GB RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GNNREL_ARXIV_DIR:?set GNNREL_ARXIV_DIR to the unzipped ogbn-arxiv release}"
: "${PRODUCTS_ZIP:?set PRODUCTS_ZIP to the ogbn-products archive}"
export PRODUCTS_CACHE="${PRODUCTS_CACHE:-/tmp/products_cache}"
STAGES="${STAGES:-/tmp/gnnrel_stages}"
mkdir -p "$STAGES" results/raw
PY="python"

stage() {  # stage NAME command...
  local name="$1"; shift
  if [ -e "$STAGES/$name" ]; then echo "[skip] $name"; return; fi
  local t0=$(date +%s)
  echo "[start] $name  $(date +%T)"
  "$@"
  echo "[done ] $name  $(( $(date +%s) - t0 )) s"
  touch "$STAGES/$name"
}

# ---- E1, E3, E4, E5 (synthetic and real benchmarks; writes the logits that E7, E8, E14 to E16 re-use)
stage run_all        $PY experiments/run.py --exp all --workers 2
# ---- E6 (tuning, synthetic) and E6R (tuning, real graphs)
stage tuning         $PY experiments/tuning.py
stage tuning_real    $PY experiments/tuning_real.py
# ---- E7 and E7b (post-hoc calibrators on saved logits)
stage calib_e1       $PY experiments/calibrators.py --src e1
stage calib_e4       $PY experiments/calibrators.py --src e4
stage cagcn_sens     $PY experiments/cagcn_sensitivity.py
# ---- E5b (post hoc mechanism test)
stage parity         $PY experiments/parity_diagnostic.py
# ---- E8 (selection theory), E9 (public-split evidence)
stage e8             $PY experiments/selection_theory.py
stage e9             $PY experiments/selection_evidence.py
# ---- E10 (inductive)
stage e10            $PY experiments/inductive.py
# ---- E11, E12, E13 (ogbn-arxiv)
stage e11_p0         $PY experiments/arxiv.py e11 --part 0 --parts 2
stage e11_p1         $PY experiments/arxiv.py e11 --part 1 --parts 2
stage e12            $PY experiments/arxiv.py e12
stage e13_p0         $PY experiments/arxiv.py e13 --part 0 --parts 2
stage e13_p1         $PY experiments/arxiv.py e13 --part 1 --parts 2
# ---- E14, E15 (protocol) and E16 (RLCP replay)
stage protocol       $PY experiments/protocol.py
stage rlcp_p0        $PY experiments/rlcp_replay.py --part 0 --parts 2
stage rlcp_p1        $PY experiments/rlcp_replay.py --part 1 --parts 2
# ---- E17, E17b, E18, E18b, E18c (ogbn-products)
stage products_prep  $PY experiments/products.py prep "$PRODUCTS_ZIP"
stage e17            $PY experiments/products.py run
stage e17b           $PY experiments/products_weighted.py
stage e18            $PY experiments/products_diag.py
stage e18b           $PY experiments/products_recal.py
stage e18c           $PY experiments/products_cw.py

# ---- compress the raw rows the way they are committed (analyze_rlcp.py reads protocol.jsonl.gz)
for f in results/raw/*.jsonl; do gzip -n -9 -c "$f" > "$f.gz"; done

# ---- analyses and figures (cheap; always re-run)
$PY experiments/analyze.py
$PY experiments/analyze_e6r.py
$PY experiments/analyze_e8.py
$PY experiments/analyze_e10.py
$PY experiments/analyze_e11.py
$PY experiments/analyze_e13.py
$PY experiments/analyze_protocol.py
$PY experiments/analyze_rlcp.py
$PY experiments/analyze_e17.py
$PY experiments/analyze_e18.py
$PY experiments/figure_e13.py
$PY experiments/figure_protocol.py
$PY experiments/figure_rlcp_products.py
$PY experiments/figure_e18.py

echo "all stages finished"
