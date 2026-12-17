#!/bin/bash
# Compare frag2snap with snapatac2.pp.import_fragments on tests/edge.tsv.
#   bash tests/run_equivalence.sh [path/to/frag2snap] [python]
# Works with Bash 3.2 (macOS) and later, and with paths containing spaces.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
abspath() { (cd "$(dirname "$1")" && echo "$(pwd)/$(basename "$1")"); }   # no readlink -f on older macOS
BIN=$(abspath "${1:-$HERE/../target/release/frag2snap}"); PY=${2:-python3}
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; cd "$W" || exit 1
$PY -c "import sys, pysam; pysam.tabix_compress(sys.argv[1], 'edge.tsv.gz', force=True)" "$HERE/edge.tsv"
gzip -c "$HERE/edge.tsv" > edge_plain.gz; cp "$HERE/edge.tsv" edge.tsv; mkdir tmp
fail=0
# (min fragments, whitelist) pairs; "-" = no whitelist. Kept as two lists so a
# path with spaces is never word-split.
MINS=(0 2 50 0 30)
WLS=(- - - "$HERE/wl.txt" "$HERE/wl.txt")
for i in 0 1 2 3 4; do
  m=${MINS[$i]}; wl=${WLS[$i]}
  # Bash < 4.4 treats "${arr[@]}" of an empty array as unbound under set -u, so the
  # whitelist arguments are written out in two branches instead of an array.
  $PY "$HERE/snapatac_import.py" edge.tsv.gz ref.h5ad "$m" "$wl" "$HERE/sizes.txt" >/dev/null 2>&1 \
    || { echo "snapatac2 failed for min=$m"; fail=1; continue; }
  for mode in ram disk; do for inp in edge.tsv.gz edge_plain.gz edge.tsv; do
    if [[ $wl == - ]]; then
      "$BIN" "$inp" -g "$HERE/sizes.txt" -m "$m" --arrays "$mode" --tempdir tmp --group-mb 1 \
          -o out.h5ad --force >/dev/null 2>&1
    else
      "$BIN" "$inp" -g "$HERE/sizes.txt" -m "$m" -w "$wl" --arrays "$mode" --tempdir tmp --group-mb 1 \
          -o out.h5ad --force >/dev/null 2>&1
    fi || { echo "frag2snap failed: min=$m $mode $inp"; fail=1; continue; }
    r=$($PY "$HERE/compare_h5ad.py" ref.h5ad out.h5ad)
    [[ $r == IDENTICAL* ]] || { echo "DIFFERENT: min=$m wl=$wl $mode $inp: $r"; fail=1; }
  done; done
done
(( fail == 0 )) && echo "all outputs identical to SnapATAC2"; exit $fail
