# frag2snap v0.2.3

Converts a 10x scATAC (or CUT&Tag) `fragments.tsv.gz` into an `.h5ad` with the
same content as `snapatac2.pp.import_fragments(..., is_paired=True)` writes: same
groups, attributes, dtypes and values (`obs` QC columns,
`obsm['fragment_paired']`, `uns['reference_sequences']`). The barcode order of
the input doesn't matter.

## Benchmarking
![Runtime and scratch disk usage benchmarking](https://github.com/raysinensis/frag2snap/blob/main/docs/frag_bench.png)

## Usage

```bash
frag2snap fragments.tsv.gz -g hg38.chrom.sizes -w cell_barcodes.txt -t 16 \
    --tempdir /local/scratch
```

Then use it in SnapATAC2 as usual:

```python
import snapatac2 as snap
adata = snap.read("sample.h5ad")
snap.pp.add_tile_matrix(adata)
```

### Output file

- `-o/--output` sets the output path. Without it, the output goes in the current
  directory, named after the input: `H3K27me3.fragments.sort.tsv.gz` becomes
  `H3K27me3.fragments.sort.h5ad`. Generic 10x names get the sample folder in front,
  so `SAMPLE/outs/fragments.tsv.gz` becomes `SAMPLE_fragments.h5ad`.
- An existing output is never overwritten unless you pass `--force`.
- The output path is checked before any work starts. While running, the file is
  written as `<output>.partial` and renamed only when complete; on error it is deleted.
- The `.partial` file also stops two jobs writing the same output: the second one
  stops straight away. A `.partial` left by a killed job is reported; delete it or
  pass `--force` (never use `--force` while another job on that output is running).

### Options that must match your SnapATAC2 call

| frag2snap | `import_fragments` | default |
|---|---|---|
| `-g/--chrom-sizes` | `chrom_sizes` | required |
| `-w/--whitelist` | `whitelist` | none |
| `-m/--min-fragments` | `min_num_fragments` | 200 |
| `--chrm` | `chrM` | `chrM,M` |

**Chromosome sizes.** Fragments on chromosomes not in this file are dropped, as in
SnapATAC2. To match `snap.genome.hg38` exactly, export it once:

```bash
python -c "import snapatac2 as s; [print(f'{k}\t{v}') for k,v in s.genome.hg38.chrom_sizes.items()]" > hg38.chrom.sizes
```

### Memory and disk

- `--arrays auto` (default) keeps the working arrays (12 bytes per stored
  fragment) in RAM if they fit in 60% of the memory available to the job (Slurm
  `--mem` limit included, page cache excluded). Otherwise it uses disk mode.
- Disk mode writes fragments into per-cell-group temp files in `--tempdir`
  (16 bytes per fragment, deleted as it goes), then sorts and writes one group at
  a time. It needs only about 10 GB of memory at any file size and uses sequential
  I/O only. Always point `--tempdir` at local disk, not network storage.
- `--arrays ram` / `--arrays disk` force one or the other.

### Other options

- `-t/--threads`: defaults to all cores; must be at least 1. Decompression scales with threads on BGZF input.
- `--compression blosc|gzip|none`: `blosc` (default) matches SnapATAC2; reading it
  from plain h5py/anndata needs `import hdf5plugin`. `gzip` is readable everywhere.

## Input rules and checks

frag2snap follows SnapATAC2 2.10's own parser (checked against its source and by
running both on the same files):

- Lines starting with `#` are skipped anywhere in the file; Windows (CRLF) line
  endings are fine.
- Column 5 (count) is optional; a missing count or `.` counts as 1.
- A count of 0 is allowed: the line is still a fragment (it counts toward
  `n_fragment`) but adds nothing to the read total, so a cell whose lines are all
  count 0 gets `frac_dup = -inf`. This is exactly what SnapATAC2 does.
- Zero-length fragments, and fragments whose end is before their start, are
  dropped silently, as SnapATAC2 does (frag2snap prints how many).
- Fragments on chromosomes missing from `--chrom-sizes` are dropped; a fragment
  may end past its chromosome's end, but not start there.
- If no cell passes the filters, the output is the same empty h5ad SnapATAC2 writes.

Wherever SnapATAC2 writes an h5ad, frag2snap's is identical. Where SnapATAC2
crashes instead, frag2snap stops with a clear message:

- a BGZF block fails its CRC32 check or doesn't decompress (corrupt file);
- the BGZF end-of-file marker is missing, which usually means a truncated copy
  (`--allow-missing-eof` overrides this if you know the file is complete);
- a malformed line: fewer than 4 columns, non-numeric start/end/count, a barcode
  of `.`, a count of 2^32 or more, or a fragment longer than 4 Gb;
- a fragment starting at or beyond its chromosome's length (usually the wrong
  `--chrom-sizes` genome);
- a chromosome listed twice in `--chrom-sizes`.

Two harmless cases that crash SnapATAC2 are accepted: blank lines, and a sixth
(strand) column with a value other than `+`, `-` or `.`.

Plain gzip input is checked by the gzip CRC. Uncompressed input has no checksum.

## Tests

`tests/run_robustness.sh` checks: `-t 0` is rejected; 1, 3 and 8 threads give
identical output; corrupted CRC32, ISIZE or block-size fields and files cut inside
a block header stop with an error and never crash; a missing EOF marker is an error
unless allowed; a missing final newline and lines crossing every read chunk give
identical output; the zero-count rule; an existing output is untouched without
`--force`; two concurrent jobs on one output let exactly one succeed; and disk mode
with many groups gives identical output and removes its temp files. It needs
`h5py`, `hdf5plugin` and `pysam` (and compares zero counts against SnapATAC2 if
installed).

`tests/run_equivalence.sh` converts `tests/edge.tsv` (a shuffled file containing
every case above) with both SnapATAC2 and frag2snap, in RAM and disk mode, with
and without a whitelist, and checks that the outputs are identical. It needs a
Python with `snapatac2`, `h5py`, `hdf5plugin` and `pysam`.

## How it works

1. BGZF blocks are inflated in parallel with libdeflate, reading ahead up to 1 GiB.
2. Pass 1 counts unique, total (`count` column) and chrM fragments per barcode.
3. Cells are selected (whitelist, `n_fragment >= min`) and sorted by barcode.
4. Pass 2 places each fragment in its cell's row: directly in memory (counting
   sort), or via per-group temp files in disk mode. No barcode sort of the file.
5. Rows are sorted by (position, length) and the h5ad is written front to back.

QC definitions (verified against SnapATAC2 2.10): `n_fragment` = unique fragments
not on chrM; `frac_dup` = 1 − unique / sum(count); `frac_mito` = chrM fragments /
unique fragments. Rows include chrM fragments.

## Platforms

- **Linux x86-64**: prebuilt binary, runs on glibc ≥ 2.17 (CentOS 7 and newer).
- **macOS (Apple Silicon and Intel), Linux ARM**: build with the included GitHub
  Actions workflow (`.github/workflows/build.yml`) or locally with
  `cargo build --release` (needs Rust and CMake). On macOS, `--arrays auto` assumes
  half of physical RAM is available; pass `--arrays disk` for very large files.

## Building from source

```bash
cargo build --release            # binary in target/release/frag2snap
```

The Linux binary is built with `cargo zigbuild --release --target
x86_64-unknown-linux-gnu.2.17`. HDF5, blosc, zstd and libdeflate are linked in
statically, so it needs no other libraries.
