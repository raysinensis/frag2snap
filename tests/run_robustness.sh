#!/bin/bash
# Robustness tests for frag2snap: bad arguments, corrupt or truncated input, chunk
# boundaries, threading, output safety and disk mode.
#   bash tests/run_robustness.sh [path/to/frag2snap] [python]
# Works with Bash 3.2 (macOS) and later. Needs a Python with h5py, hdf5plugin and pysam. The zero-count test also compares
# against SnapATAC2 when it is installed.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
abspath() { (cd "$(dirname "$1")" && echo "$(pwd)/$(basename "$1")"); }   # no readlink -f on older macOS
BIN=$(abspath "${1:-$HERE/../target/release/frag2snap}"); PY=${2:-python3}
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; cd "$W" || exit 1; mkdir tmp

pass=0; fail=0
ok()  { echo "PASS  $1"; pass=$((pass + 1)); }
bad() { echo "FAIL  $1"; [[ -n ${2:-} ]] && echo "      $2"; fail=$((fail + 1)); }
same() { [[ $("$PY" "$HERE/compare_h5ad.py" "$1" "$2") == IDENTICAL* ]]; }
# run frag2snap; $RC = exit code, $ERR = stderr+stdout
f2s() { ERR=$("$BIN" "$@" 2>&1); RC=$?; }
# an error is clean when the exit code is 1 (not a crash/abort) and nothing panicked
clean_error() { [[ $RC -eq 1 ]] && ! grep -qi "panic" <<<"$ERR"; }

# ---------- test data ----------
$PY - <<'EOF'
import random, gzip, struct, pysam
random.seed(11)
sizes = {"chr1": 2_000_000, "chr2": 1_500_000, "chrM": 16_569}
cells = [f"{''.join(random.choice('ACGT') for _ in range(16))}-1" for _ in range(400)]
rows = []
for _ in range(300_000):
    c = random.choices(list(sizes), weights=[50, 45, 5])[0]
    s = random.randint(0, sizes[c] - 1); e = s + random.randint(20, 800)
    rows.append((c, s, e, random.choice(cells), random.choice([1, 1, 1, 2, 3])))
order = {c: i for i, c in enumerate(sizes)}
rows.sort(key=lambda r: (order[r[0]], r[1], r[2]))
text = "# test\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows)
open("f.tsv", "w").write(text)
open("f_nonl.tsv", "w").write(text.rstrip("\n"))           # no final newline
pysam.tabix_compress("f.tsv", "f.tsv.gz", force=True)
pysam.tabix_compress("f_nonl.tsv", "f_nonl.tsv.gz", force=True)
with gzip.open("f_plain.gz", "wt") as g: g.write(text)
open("sizes.txt", "w").write("".join(f"{k}\t{v}\n" for k, v in sizes.items()))

# BGZF corruption variants
d = open("f.tsv.gz", "rb").read()
blocks, p = [], 0
while p < len(d):
    xlen = struct.unpack("<H", d[p + 10:p + 12])[0]
    bsize = struct.unpack("<H", d[p + 16:p + 18])[0] + 1
    blocks.append((p, bsize)); p += bsize
p, b = blocks[len(blocks) // 2]
def save(name, data): open(name, "wb").write(bytes(data))
x = bytearray(d); x[p + b - 8] ^= 0xFF; save("crc.gz", x)                     # CRC32 field
x = bytearray(d); v = struct.unpack("<I", d[p + b - 4:p + b])[0]
x[p + b - 4:p + b] = struct.pack("<I", v + 1); save("isize1.gz", x)           # ISIZE off by one
x = bytearray(d); x[p + b - 4:p + b] = struct.pack("<I", 4_000_000_000); save("isize_huge.gz", x)
x = bytearray(d); x[p + 16:p + 18] = struct.pack("<H", 3); save("bsize_tiny.gz", x)   # BSIZE field
x = bytearray(d); x[p + b - 4:p + b] = struct.pack("<I", 0); save("isize0.gz", x)      # data block claims to be empty
x = bytearray(d); x[p + b - 8:p + b] = struct.pack("<II", 0, 0); save("isize0_crc0.gz", x)  # ...with the empty CRC too
save("cut_header.gz", d[:p + 10])                                             # cut inside a header
save("no_eof.gz", d[:-28])                                                    # complete, EOF block removed

# zero counts: one cell with some count-0 lines, one cell with only count-0 lines
z = ["chr1\t100\t300\tMIXED-1\t2", "chr1\t400\t600\tMIXED-1\t0", "chr2\t50\t90\tMIXED-1\t1",
     "chr1\t700\t900\tZEROS-1\t0", "chr2\t10\t60\tZEROS-1\t0"]
open("zero.tsv", "w").write("\n".join(z) + "\n")
pysam.tabix_compress("zero.tsv", "zero.tsv.gz", force=True)
EOF

# reference output
f2s f.tsv.gz -g sizes.txt -m 0 -t 2 -o ref.h5ad
[[ $RC -eq 0 ]] || { echo "could not make the reference output: $ERR"; exit 1; }

# ---------- arguments and threads ----------
for v in 0 65537; do
  f2s f.tsv.gz -g sizes.txt --read-chunk-kb $v -o rc.h5ad
  [[ $RC -ne 0 && ! -e rc.h5ad ]] && ok "--read-chunk-kb $v is rejected" || bad "--read-chunk-kb $v is rejected" "$ERR"
done
f2s f.tsv.gz -g sizes.txt -m 0 -t 2 --read-chunk-kb 65536 -o rcmax.h5ad
[[ $RC -eq 0 ]] && same ref.h5ad rcmax.h5ad && ok "--read-chunk-kb 65536 (maximum) -> identical" || bad "--read-chunk-kb 65536" "$ERR"

f2s f.tsv.gz -g sizes.txt -t 0 -o t0.h5ad
[[ $RC -ne 0 && ! -e t0.h5ad ]] && ok "-t 0 is rejected" || bad "-t 0 is rejected" "$ERR"

for t in 1 3 8; do
  f2s f.tsv.gz -g sizes.txt -m 0 -t $t -o t$t.h5ad
  [[ $RC -eq 0 ]] && same ref.h5ad t$t.h5ad && ok "-t $t gives identical output" || bad "-t $t gives identical output" "$ERR"
done

# ---------- corrupt / truncated BGZF ----------
f2s crc.gz -g sizes.txt -o x.h5ad
clean_error && grep -q "CRC mismatch" <<<"$ERR" && ok "corrupted CRC32 -> error" || bad "corrupted CRC32 -> error" "$ERR"
f2s isize1.gz -g sizes.txt -o x.h5ad
clean_error && grep -q "BGZF" <<<"$ERR" && ok "ISIZE off by one -> error" || bad "ISIZE off by one -> error" "$ERR"
f2s isize_huge.gz -g sizes.txt -o x.h5ad
clean_error && ok "ISIZE of 4 GB -> error (no huge allocation)" || bad "ISIZE of 4 GB -> error" "$ERR"
f2s isize0.gz -g sizes.txt -o x.h5ad
clean_error && grep -q "BGZF" <<<"$ERR" && ok "data block with ISIZE 0 -> error, not silently skipped" || bad "data block with ISIZE 0" "$ERR"
f2s isize0_crc0.gz -g sizes.txt -o x.h5ad
clean_error && grep -q "BGZF" <<<"$ERR" && ok "data block with ISIZE 0 and empty CRC -> error" || bad "data block with ISIZE 0 and empty CRC" "$ERR"
f2s bsize_tiny.gz -g sizes.txt -o x.h5ad
clean_error && ok "corrupted block size -> error, no panic" || bad "corrupted block size -> error, no panic" "$ERR"
f2s cut_header.gz -g sizes.txt -o x.h5ad --allow-missing-eof
clean_error && ok "file cut inside a block header -> error, no panic" || bad "file cut inside a block header" "$ERR"
f2s no_eof.gz -g sizes.txt -o x.h5ad
clean_error && grep -q "end-of-file marker" <<<"$ERR" && ok "missing EOF marker -> error" || bad "missing EOF marker -> error" "$ERR"
f2s no_eof.gz -g sizes.txt -m 0 -t 2 -o noeof.h5ad --allow-missing-eof
[[ $RC -eq 0 ]] && same ref.h5ad noeof.h5ad && ok "missing EOF marker + --allow-missing-eof -> identical" \
  || bad "missing EOF + --allow-missing-eof" "$ERR"
ls ./*.partial >/dev/null 2>&1 && bad "failed runs leave no .partial files" || ok "failed runs leave no .partial files"

# ---------- line boundaries ----------
for f in f_nonl.tsv.gz f_nonl.tsv; do
  f2s $f -g sizes.txt -m 0 -o nonl.h5ad --force
  [[ $RC -eq 0 ]] && same ref.h5ad nonl.h5ad && ok "no final newline ($f) -> identical" || bad "no final newline ($f)" "$ERR"
done
for f in f.tsv.gz f_plain.gz f.tsv; do
  f2s $f -g sizes.txt -m 0 -t 3 --read-chunk-kb 1 -o chunk.h5ad --force
  [[ $RC -eq 0 ]] && same ref.h5ad chunk.h5ad && ok "1 KB chunks, lines crossing every chunk ($f) -> identical" \
    || bad "lines crossing chunks ($f)" "$ERR"
done

# ---------- zero counts ----------
# Defined as in SnapATAC2: a count-0 line is still a fragment (it counts toward
# n_fragment) but adds 0 to the read total, so a cell whose lines are all count 0
# gets frac_dup = 1 - n/0 = -inf.
f2s zero.tsv.gz -g sizes.txt -m 0 -o zero.h5ad
zres=$($PY - <<'EOF'
import h5py, hdf5plugin, math
f = h5py.File("zero.h5ad")
cells = [x.decode() for x in f["obs/index"][:]]
nf = dict(zip(cells, f["obs/n_fragment"][:])); fd = dict(zip(cells, f["obs/frac_dup"][:]))
ok = (nf["MIXED-1"] == 3 and abs(fd["MIXED-1"] - (1 - 3 / 3)) < 1e-12
      and nf["ZEROS-1"] == 2 and fd["ZEROS-1"] == -math.inf)
print("ok" if ok else f"unexpected: {nf} {fd}")
EOF
)
[[ $RC -eq 0 && $zres == ok ]] && ok "zero counts follow the defined rule" || bad "zero counts" "$ERR $zres"
if $PY -c "import snapatac2" 2>/dev/null; then
  $PY "$HERE/snapatac_import.py" zero.tsv.gz zero_ref.h5ad 0 - sizes.txt >/dev/null 2>&1
  same zero_ref.h5ad zero.h5ad && ok "zero counts identical to SnapATAC2" || bad "zero counts vs SnapATAC2"
else
  echo "SKIP  zero counts vs SnapATAC2 (snapatac2 not installed)"
fi

# ---------- output safety ----------
cp ref.h5ad keep.h5ad; before=$(cksum < keep.h5ad)
f2s f.tsv.gz -g sizes.txt -o keep.h5ad
[[ $RC -ne 0 && $(cksum < keep.h5ad) == "$before" ]] && ok "existing output without --force is left untouched" \
  || bad "existing output without --force" "$ERR"

"$BIN" f.tsv.gz -g sizes.txt -m 0 -t 1 -o race.h5ad > race1.log 2>&1 & p1=$!
"$BIN" f.tsv.gz -g sizes.txt -m 0 -t 1 -o race.h5ad > race2.log 2>&1 & p2=$!
wait $p1; r1=$?; wait $p2; r2=$?
if (( (r1 == 0) + (r2 == 0) == 1 )) && same ref.h5ad race.h5ad; then
  ok "two concurrent jobs, same output: exactly one succeeds, output intact"
else
  bad "two concurrent jobs, same output" "exit codes $r1 $r2; $(cat race1.log race2.log | grep -i error)"
fi

touch stale.h5ad.partial
f2s f.tsv.gz -g sizes.txt -m 0 -o stale.h5ad
[[ $RC -ne 0 ]] && grep -q "another frag2snap" <<<"$ERR" && ok "leftover .partial is reported" || bad "leftover .partial" "$ERR"
f2s f.tsv.gz -g sizes.txt -m 0 -t 2 -o stale.h5ad --force
[[ $RC -eq 0 ]] && same ref.h5ad stale.h5ad && ok "--force replaces a leftover .partial" || bad "--force with leftover .partial" "$ERR"

# ---------- disk mode ----------
f2s f.tsv.gz -g sizes.txt -m 0 -t 3 --arrays disk --tempdir tmp --group-mb 1 -o disk.h5ad
ngroups=$(grep -o "disk mode: [0-9]* cell groups" <<<"$ERR" | grep -o "[0-9]*")
[[ $RC -eq 0 && ${ngroups:-0} -gt 1 ]] && same ref.h5ad disk.h5ad && [[ -z $(ls -A tmp) ]] \
  && ok "disk mode with $ngroups groups -> identical, temp files removed" || bad "disk mode, several groups" "$ERR"

echo "----"; echo "$pass passed, $fail failed"
exit $(( fail > 0 ))
