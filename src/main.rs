//! frag2snap: convert a 10x scATAC fragments file into a SnapATAC2-compatible .h5ad
//! (same layout as `snapatac2.pp.import_fragments(..., is_paired=True)`), fast.
//!
//! Strategy
//!   * BGZF blocks are inflated in parallel with libdeflate.
//!   * Pass 1 counts unique / total / chrM fragments per barcode (no sorting).
//!   * Cells are selected (whitelist and/or min fragments) and sorted by barcode.
//!   * Pass 2 scatters each fragment straight into its cell's row of the CSR
//!     arrays (counting sort via per-cell atomic cursors).
//!   * Each row is then sorted by (genomic position, length), which makes the
//!     output identical to SnapATAC2's regardless of thread scheduling.

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use hdf5::types::VarLenUnicode;
use hdf5::{Group, H5Type, Location};
use memmap2::{Mmap, MmapMut, MmapOptions};
use ndarray::aview1;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::Mutex;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, ValueEnum, Debug)]
enum Compression {
    /// blosc + zstd level 5, byte shuffle (what SnapATAC2 writes; Python readers need `import hdf5plugin`)
    Blosc,
    /// gzip/deflate level 1 (readable everywhere, slower to write)
    Gzip,
    /// no compression (fastest, largest file)
    None,
}

#[derive(Clone, Copy, ValueEnum, Debug, PartialEq)]
enum Arrays {
    /// RAM if they fit in 60% of the memory available to the job, else --tempdir
    Auto,
    /// always RAM
    Ram,
    /// always --tempdir (low memory, slower)
    Disk,
}

#[derive(Parser, Debug)]
#[command(version, about = "Fast 10x scATAC fragments -> SnapATAC2-compatible h5ad (paired-end)")]
struct Args {
    /// Fragment file: BGZF .tsv.gz (parallel), plain .gz, or uncompressed .tsv
    fragments: PathBuf,
    /// Output .h5ad (default: named after the input, in the current directory)
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Overwrite the output file if it already exists
    #[arg(long)]
    force: bool,
    /// Accept a BGZF file without the end-of-file marker (normally a sign of truncation)
    #[arg(long)]
    allow_missing_eof: bool,
    /// Chromosome sizes: "name<TAB>length" per line (e.g. a .chrom.sizes or .fa.fai file).
    /// Fragments on other chromosomes are dropped, as in SnapATAC2.
    #[arg(short = 'g', long)]
    chrom_sizes: PathBuf,
    /// Cell barcodes to keep, one per line (optional)
    #[arg(short, long)]
    whitelist: Option<PathBuf>,
    /// Keep cells with at least this many unique non-mitochondrial fragments
    #[arg(short, long, default_value_t = 200)]
    min_fragments: u64,
    /// Mitochondrial chromosome names
    #[arg(long, value_delimiter = ',', default_value = "chrM,M")]
    chrm: Vec<String>,
    /// Threads (default: all cores)
    #[arg(short, long, value_parser = clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,
    /// Directory for working arrays if they don't fit in the job's memory
    /// (default: next to the output file). Use local disk, not network storage.
    #[arg(long)]
    tempdir: Option<PathBuf>,
    /// Where the working arrays (12 bytes per stored fragment) live
    #[arg(long, value_enum, default_value_t = Arrays::Auto)]
    arrays: Arrays,
    /// Compression of the output arrays
    #[arg(long, value_enum, default_value_t = Compression::Blosc)]
    compression: Compression,
    /// HDF5 chunk length (elements) for the fragment arrays
    #[arg(long, default_value_t = 1 << 18)]
    chunk_size: usize,
    /// Disk mode: memory per cell group in MB (default: from available memory)
    #[arg(long, hide = true)]
    group_mb: Option<u64>,
    /// Testing: decompressed bytes per work item, in KB (1-65536, default 8192)
    #[arg(long, hide = true, value_parser = clap::value_parser!(u64).range(1..=65536))]
    read_chunk_kb: Option<u64>,
}

// ---------------------------------------------------------------------------
// Input: decompressed chunks, delivered in rounds of up to `n` chunks
// ---------------------------------------------------------------------------

/// Decompressed bytes per work item (~8 MB); smaller only in tests (--read-chunk-kb).
static TARGET_CHUNK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(8 << 20);

enum Source {
    /// BGZF: memory-mapped file + cursor (byte offset of next block)
    Bgzf { map: Mmap, pos: usize, ahead: usize },
    /// Ordinary gzip: single-threaded streaming fallback
    Gzip { rdr: Box<dyn Read + Send> },
    /// Uncompressed text
    Plain { map: Mmap, pos: usize },
}

/// The empty block every BGZF writer (bgzip, htslib) appends at the end of the file.
const BGZF_EOF: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 0x06, 0, 0x42, 0x43, 0x02, 0, 0x1b, 0, 0x03, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
static ALLOW_MISSING_EOF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Returns (total block size, isize) if `b` starts with a complete, well-formed
/// BGZF block. Every field is range-checked, so a corrupt header can never make
/// later slicing panic or trigger a huge allocation.
fn bgzf_block(b: &[u8]) -> Option<(usize, usize)> {
    if b.len() < 18 || b[0] != 0x1f || b[1] != 0x8b || b[2] != 8 || b[3] & 4 == 0 {
        return None;
    }
    let xlen = u16::from_le_bytes([b[10], b[11]]) as usize;
    let end = 12 + xlen;
    if b.len() < end {
        return None;
    }
    let mut p = 12;
    while p + 4 <= end {
        let (si1, si2) = (b[p], b[p + 1]);
        let slen = u16::from_le_bytes([b[p + 2], b[p + 3]]) as usize;
        if p + 4 + slen > end {
            return None;
        }
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            let bsize = u16::from_le_bytes([b[p + 4], b[p + 5]]) as usize + 1;
            // header + at least an empty deflate stream + CRC32 + ISIZE
            if bsize < end + 8 + 2 || b.len() < bsize {
                return None;
            }
            let isize = u32::from_le_bytes(b[bsize - 4..bsize].try_into().unwrap()) as usize;
            if isize > 65536 {
                return None; // BGZF blocks hold at most 64 KiB
            }
            return Some((bsize, isize));
        }
        p += 4 + slen;
    }
    None
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let map = unsafe { Mmap::map(&f)? };
        #[cfg(unix)]
        let _ = map.advise(memmap2::Advice::Sequential);
        if map.len() >= 2 && map[0] == 0x1f && map[1] == 0x8b {
            if bgzf_block(&map).is_some() {
                if !map.ends_with(&BGZF_EOF) {
                    if ALLOW_MISSING_EOF.load(Ordering::Relaxed) {
                        static W: std::sync::Once = std::sync::Once::new();
                        W.call_once(|| eprintln!("warning: BGZF end-of-file marker missing; continuing because of --allow-missing-eof"));
                    } else {
                        bail!(
                            "{}: BGZF end-of-file marker is missing, so the file is probably truncated \
                             (an incomplete copy or download). Check it against the original; if you are \
                             sure it is complete, rerun with --allow-missing-eof.",
                            path.display()
                        );
                    }
                }
                return Ok(Source::Bgzf { map, pos: 0, ahead: 0 });
            }
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!("note: input is plain gzip, not BGZF; decompression will be single-threaded \
                           (recompress with `bgzip -@ N` for full speed)")
            });
            let f = File::open(path)?;
            let rdr = flate2::read::MultiGzDecoder::new(std::io::BufReader::with_capacity(1 << 22, f));
            return Ok(Source::Gzip { rdr: Box::new(rdr) });
        }
        Ok(Source::Plain { map, pos: 0 })
    }

    fn total_bytes(&self) -> Option<usize> {
        match self {
            Source::Bgzf { map, .. } | Source::Plain { map, .. } => Some(map.len()),
            Source::Gzip { .. } => None,
        }
    }
    fn position(&self) -> usize {
        match self {
            Source::Bgzf { pos, .. } | Source::Plain { pos, .. } => *pos,
            Source::Gzip { .. } => 0,
        }
    }

    /// Next round of up to `n` decompressed chunks. Empty vec = end of input.
    fn next_round(&mut self, n: usize) -> Result<Vec<Vec<u8>>> {
        match self {
            Source::Bgzf { map, pos, ahead } => {
                // Ask the kernel to read ~1 GiB ahead asynchronously, so a cold file
                // streams at full disk speed instead of one small readahead at a time.
                #[cfg(unix)]
                {
                    const PREFETCH: usize = 1 << 30;
                    let want = (*pos + PREFETCH).min(map.len());
                    if want > *ahead + (64 << 20) || (want == map.len() && *ahead < want) {
                        let start = (*ahead).max(*pos) & !4095;
                        let _ = map.advise_range(memmap2::Advice::WillNeed, start, want - start);
                        *ahead = want;
                    }
                }
                #[cfg(not(unix))]
                let _ = ahead;
                // Collect block ranges for n chunks, then inflate in parallel.
                let mut jobs: Vec<Vec<(usize, usize, usize)>> = Vec::with_capacity(n);
                for _ in 0..n {
                    let mut job = Vec::new();
                    let mut acc = 0usize;
                    let target = TARGET_CHUNK.load(Ordering::Relaxed);
                    while acc < target && *pos < map.len() {
                        let (bsize, isize) = bgzf_block(&map[*pos..])
                            .with_context(|| format!("corrupt BGZF block at byte {}", *pos))?;
                        // Blocks that claim to be empty (ISIZE 0, e.g. the EOF block) are
                        // still inflated and CRC-checked: a corrupt ISIZE of 0 must not
                        // make a block of real data disappear silently.
                        job.push((*pos, bsize, isize));
                        acc += isize;
                        *pos += bsize;
                    }
                    if job.is_empty() {
                        break;
                    }
                    jobs.push(job);
                }
                let map: &Mmap = map;
                jobs.into_par_iter()
                    .map(|job| -> Result<Vec<u8>> {
                        let total: usize = job.iter().map(|j| j.2).sum();
                        let mut out = vec![0u8; total];
                        let mut d = libdeflater::Decompressor::new();
                        let mut o = 0;
                        for (p, bsize, isize) in job {
                            let blk = &map[p..p + bsize];
                            let xlen = u16::from_le_bytes([blk[10], blk[11]]) as usize;
                            let cdata = &blk[12 + xlen..bsize - 8];
                            let got = d
                                .deflate_decompress(cdata, &mut out[o..o + isize])
                                .map_err(|e| anyhow::anyhow!("corrupt BGZF block at byte {p}: inflate failed ({e:?})"))?;
                            if got != isize {
                                bail!("corrupt BGZF block at byte {p}: size mismatch");
                            }
                            let crc = u32::from_le_bytes(blk[bsize - 8..bsize - 4].try_into().unwrap());
                            if libdeflater::crc32(&out[o..o + isize]) != crc {
                                bail!("CRC mismatch in BGZF block at byte {p}: the file is corrupt");
                            }
                            o += isize;
                        }
                        Ok(out)
                    })
                    .collect()
            }
            Source::Plain { map, pos } => {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    if *pos >= map.len() {
                        break;
                    }
                    let e = (*pos + TARGET_CHUNK.load(Ordering::Relaxed)).min(map.len());
                    v.push(map[*pos..e].to_vec());
                    *pos = e;
                }
                Ok(v)
            }
            Source::Gzip { rdr } => {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    let target = TARGET_CHUNK.load(Ordering::Relaxed);
                    let mut buf = Vec::with_capacity(target);
                    rdr.by_ref().take(target as u64).read_to_end(&mut buf)?;
                    if buf.is_empty() {
                        break;
                    }
                    v.push(buf);
                }
                Ok(v)
            }
        }
    }
}

/// Run `f(state, line)` over every line of the input (without trailing newline).
/// `states.len()` chunks are processed in parallel per round; lines spanning
/// chunk boundaries are stitched and handed to `states[0]`.
fn for_each_line<S: Send>(
    path: &Path,
    states: &mut [S],
    label: &str,
    f: impl Fn(&mut S, &[u8]) + Sync,
) -> Result<()> {
    let mut src = Source::open(path)?;
    let total = src.total_bytes();
    let mut carry: Vec<u8> = Vec::new();
    let t0 = Instant::now();
    let mut done_bytes = 0usize;
    let mut last_report = Instant::now();
    loop {
        let chunks = src.next_round(states.len())?;
        if chunks.is_empty() {
            break;
        }
        // Body of each chunk: from after its first '\n' to its last '\n'.
        let bounds: Vec<Option<(usize, usize)>> = chunks
            .iter()
            .map(|c| {
                let a = memchr::memchr(b'\n', c)?;
                let b = memchr::memrchr(b'\n', c)?;
                Some((a + 1, b + 1))
            })
            .collect();
        states
            .par_iter_mut()
            .zip(chunks.par_iter().zip(bounds.par_iter()))
            .for_each(|(st, (c, bd))| {
                if let Some((a, b)) = *bd {
                    for line in c[a..b].split(|&x| x == b'\n') {
                        if !line.is_empty() {
                            f(st, line);
                        }
                    }
                }
            });
        // Stitch boundaries sequentially.
        for (c, bd) in chunks.iter().zip(&bounds) {
            match bd {
                Some((a, b)) => {
                    carry.extend_from_slice(&c[..*a - 1]);
                    if !carry.is_empty() {
                        f(&mut states[0], &carry);
                    }
                    carry.clear();
                    carry.extend_from_slice(&c[*b..]);
                }
                None => carry.extend_from_slice(c),
            }
            done_bytes += c.len();
        }
        if last_report.elapsed().as_secs_f64() > 10.0 {
            last_report = Instant::now();
            let secs = t0.elapsed().as_secs_f64();
            match total {
                Some(t) => eprintln!(
                    "  [{label}] {:.1}% of input, {:.0} MB/s decompressed",
                    100.0 * src.position() as f64 / t as f64,
                    done_bytes as f64 / 1e6 / secs
                ),
                None => eprintln!("  [{label}] {:.1} GB decompressed", done_bytes as f64 / 1e9),
            }
        }
    }
    if !carry.is_empty() {
        f(&mut states[0], &carry);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Line parsing
// ---------------------------------------------------------------------------

struct Frag<'a> {
    chrom: &'a [u8],
    start: u64,
    end: u64,
    barcode: &'a [u8],
    count: u64,
}

#[inline]
fn parse_u64(s: &[u8]) -> Option<u64> {
    if s.is_empty() || s.len() > 19 {
        return None;
    }
    let mut v: u64 = 0;
    for &c in s {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        v = v * 10 + d as u64;
    }
    Some(v)
}

enum Parsed<'a> {
    /// comment or empty line
    Skip,
    /// zero-length fragment (end <= start): SnapATAC2 drops these silently
    Empty,
    /// malformed line, with the reason
    Bad(&'static str),
    Frag(Frag<'a>),
}

#[inline]
fn parse_line(mut line: &[u8]) -> Parsed<'_> {
    if line.last() == Some(&b'\r') {
        line = &line[..line.len() - 1];
    }
    if line.is_empty() || line[0] == b'#' {
        return Parsed::Skip;
    }
    let mut it = memchr::memchr_iter(b'\t', line);
    let (Some(t1), Some(t2), Some(t3)) = (it.next(), it.next(), it.next()) else {
        return Parsed::Bad("fewer than 4 tab-separated columns");
    };
    // Column 5 (count) is optional; "." means 1, as in SnapATAC2. Columns 6+ are ignored.
    let (bc_end, count) = match it.next() {
        Some(t4) => {
            let t5 = it.next().unwrap_or(line.len());
            let c = &line[t4 + 1..t5];
            if c == b"." {
                (t4, 1)
            } else {
                match parse_u64(c) {
                    Some(c) if c <= u32::MAX as u64 => (t4, c),
                    _ => return Parsed::Bad("count (column 5) is not a whole number below 2^32"),
                }
            }
        }
        None => (line.len(), 1),
    };
    let (Some(start), Some(end)) = (parse_u64(&line[t1 + 1..t2]), parse_u64(&line[t2 + 1..t3])) else {
        return Parsed::Bad("start or end is not a whole number");
    };
    if t1 == 0 || bc_end == t3 + 1 || &line[t3 + 1..bc_end] == b"." {
        return Parsed::Bad("empty or missing (\".\") chromosome or barcode");
    }
    // SnapATAC2 keeps only fragments with end - start > 0 (end before start counts as 0).
    if end <= start {
        return Parsed::Empty;
    }
    if end - start > u32::MAX as u64 {
        return Parsed::Bad("fragment longer than 4 Gb");
    }
    Parsed::Frag(Frag { chrom: &line[..t1], start, end, barcode: &line[t3 + 1..bc_end], count })
}

/// Collects problems found while reading, for one clear error after pass 1.
#[derive(Default)]
struct Checker {
    empty: AtomicU64,
    bad: AtomicU64,
    out_of_range: AtomicU64,
    first: Mutex<Option<String>>,
}
impl Checker {
    #[cold]
    fn note(&self, n: &AtomicU64, line: &[u8], why: &str) {
        n.fetch_add(1, Ordering::Relaxed);
        let mut f = self.first.lock().unwrap();
        if f.is_none() {
            *f = Some(format!("{why}: \"{}\"", String::from_utf8_lossy(&line[..line.len().min(200)])));
        }
    }
    fn check(&self) -> Result<()> {
        let e = self.empty.load(Ordering::Relaxed);
        if e > 0 {
            eprintln!("  note: skipped {e} zero-length fragment(s) (end <= start), as SnapATAC2 does");
        }
        let (b, r) = (self.bad.load(Ordering::Relaxed), self.out_of_range.load(Ordering::Relaxed));
        if b + r > 0 {
            bail!(
                "{b} malformed line(s) and {r} fragment(s) starting beyond their chromosome's end \
                 (wrong --chrom-sizes genome?). First problem: {}",
                self.first.lock().unwrap().as_deref().unwrap_or("")
            );
        }
        Ok(())
    }
}

/// Parse a line and keep it only if it is a fragment on a known chromosome
/// that starts inside it (SnapATAC2 refuses starts at or past the end).
#[inline]
fn accept<'a>(line: &'a [u8], cc: &mut ChromCache, chk: &Checker) -> Option<(Frag<'a>, ChromInfo)> {
    match parse_line(line) {
        Parsed::Skip => None,
        Parsed::Empty => {
            chk.empty.fetch_add(1, Ordering::Relaxed);
            None
        }
        Parsed::Bad(why) => {
            chk.note(&chk.bad, line, why);
            None
        }
        Parsed::Frag(fr) => {
            let ci = cc.get(fr.chrom)?;
            if fr.start >= ci.len {
                chk.note(&chk.out_of_range, line, "fragment starts beyond its chromosome's end");
                return None;
            }
            Some((fr, ci))
        }
    }
}

/// Chromosome lookup with a one-entry cache (files are position-sorted).
#[derive(Clone, Copy)]
struct ChromInfo {
    offset: u64,
    len: u64,
    mito: bool,
}

struct Genome {
    names: Vec<String>, // lexicographic order (SnapATAC2's order)
    lengths: Vec<u64>,
    map: FxHashMap<Vec<u8>, ChromInfo>,
}

struct ChromCache<'g> {
    g: &'g Genome,
    last: Vec<u8>,
    last_info: Option<ChromInfo>,
}
impl<'g> ChromCache<'g> {
    fn new(g: &'g Genome) -> Self {
        ChromCache { g, last: Vec::new(), last_info: None }
    }
    #[inline]
    fn get(&mut self, c: &[u8]) -> Option<ChromInfo> {
        if c != self.last.as_slice() {
            self.last.clear();
            self.last.extend_from_slice(c);
            self.last_info = self.g.map.get(c).copied();
        }
        self.last_info
    }
}

fn read_genome(path: &Path, chrm: &[String]) -> Result<Genome> {
    let mut v: Vec<(String, u64)> = Vec::new();
    for line in BufReader::new(File::open(path).with_context(|| format!("opening {}", path.display()))?).lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut f = line.split(|c: char| c == '\t' || c == ' ').filter(|s| !s.is_empty());
        let name = f.next().unwrap().to_string();
        let len: u64 = f
            .next()
            .with_context(|| format!("chrom sizes line without length: {line}"))?
            .parse()
            .with_context(|| format!("bad length in chrom sizes: {line}"))?;
        v.push((name, len));
    }
    v.sort();
    for w in v.windows(2) {
        if w[0].0 == w[1].0 {
            bail!("chromosome {} is listed more than once in {}", w[0].0, path.display());
        }
    }
    let mut map = FxHashMap::default();
    let mut off = 0u64;
    for (n, l) in &v {
        map.insert(n.as_bytes().to_vec(), ChromInfo { offset: off, len: *l, mito: chrm.iter().any(|m| m == n) });
        off += l;
    }
    if v.is_empty() {
        bail!("no chromosomes in {}", path.display());
    }
    Ok(Genome { names: v.iter().map(|x| x.0.clone()).collect(), lengths: v.iter().map(|x| x.1).collect(), map })
}

// ---------------------------------------------------------------------------
// Working arrays (RAM or disk-backed mmap)
// ---------------------------------------------------------------------------

struct Buf<T> {
    _map: MmapMut,
    ptr: *mut T,
    len: usize,
}
unsafe impl<T: Send> Send for Buf<T> {}
unsafe impl<T: Sync> Sync for Buf<T> {}
impl<T: Copy> Buf<T> {
    fn new(len: usize, disk: Option<&Path>, name: &str) -> Result<Self> {
        let bytes = (len * std::mem::size_of::<T>()).max(1);
        let mut map = match disk {
            None => MmapOptions::new().len(bytes).map_anon()?,
            Some(dir) => {
                let p = dir.join(format!(".frag2snap.{}.{name}.tmp", std::process::id()));
                let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&p)
                    .with_context(|| format!("creating temp file {}", p.display()))?;
                f.set_len(bytes as u64)?;
                let m = unsafe { MmapMut::map_mut(&f)? };
                let _ = std::fs::remove_file(&p); // unlinked; lives until unmapped
                m
            }
        };
        let ptr = map.as_mut_ptr() as *mut T;
        Ok(Buf { _map: map, ptr, len })
    }
    fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// Caller guarantees no two threads write the same index.
    #[inline]
    unsafe fn write(&self, i: usize, v: T) {
        debug_assert!(i < self.len);
        *self.ptr.add(i) = v;
    }
    /// Caller guarantees disjoint ranges across threads.
    #[allow(clippy::mut_from_ref)]
    unsafe fn range_mut(&self, a: usize, b: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.ptr.add(a), b - a)
    }
}

#[cfg(target_os = "linux")]
fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or(8 << 30)
}

/// macOS has no reliable "available memory" figure; count on half of physical RAM.
#[cfg(target_os = "macos")]
fn mem_available() -> u64 {
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let r = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            &mut v as *mut u64 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if r == 0 && v > 0 {
        v / 2
    } else {
        8 << 30
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn mem_available() -> u64 {
    8 << 30
}

/// Memory this process may still use: the smaller of the node's free memory and
/// the room left under any cgroup limit (Slurm --mem), checking the cgroup and all
/// its parents, for cgroup v2 and v1. Only anonymous memory counts as used: page
/// cache (e.g. the input file just read) is charged to the cgroup but reclaimable.
fn memory_budget() -> u64 {
    let read = |p: &Path| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<u64>().ok());
    let stat = |p: &Path, key: &str| -> Option<u64> {
        std::fs::read_to_string(p).ok()?.lines().find_map(|l| {
            let mut f = l.split_whitespace();
            (f.next()? == key).then(|| f.next()?.parse().ok()).flatten()
        })
    };
    let mut budget = mem_available();
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            let mut f = line.splitn(3, ':');
            let (_, ctrl, path) = (f.next(), f.next().unwrap_or(""), f.next().unwrap_or(""));
            let (root, lim, anon_key) = if ctrl.is_empty() {
                (PathBuf::from("/sys/fs/cgroup"), "memory.max", "anon")
            } else if ctrl.split(',').any(|c| c == "memory") {
                (PathBuf::from("/sys/fs/cgroup/memory"), "memory.limit_in_bytes", "total_rss")
            } else {
                continue;
            };
            let mut dir = root.join(path.trim_start_matches('/'));
            loop {
                if let Some(l) = read(&dir.join(lim)) {
                    if l < (1u64 << 60) {
                        let used = stat(&dir.join("memory.stat"), anon_key).unwrap_or(0);
                        budget = budget.min(l.saturating_sub(used));
                    }
                }
                if dir == root || !dir.pop() {
                    break;
                }
            }
        }
    }
    budget
}

// ---------------------------------------------------------------------------
// HDF5 output (mirrors SnapATAC2 2.x / anndata-rs layout)
// ---------------------------------------------------------------------------

fn vs(s: &str) -> VarLenUnicode {
    VarLenUnicode::from_str(s).unwrap()
}
fn sattr(loc: &Location, k: &str, v: &str) -> Result<()> {
    loc.new_attr::<VarLenUnicode>().create(k)?.write_scalar(&vs(v))?;
    Ok(())
}
fn sattr_arr(loc: &Location, k: &str, v: &[&str]) -> Result<()> {
    let a: Vec<VarLenUnicode> = v.iter().map(|s| vs(s)).collect();
    loc.new_attr::<VarLenUnicode>().shape(a.len()).create(k)?.write(aview1(&a))?;
    Ok(())
}
fn enc(loc: &Location, ty: &str, ver: &str) -> Result<()> {
    sattr(loc, "encoding-type", ty)?;
    sattr(loc, "encoding-version", ver)
}
fn dict_group(parent: &Group, name: &str) -> Result<Group> {
    let g = parent.create_group(name)?;
    enc(&g, "dict", "0.1.0")?;
    Ok(g)
}

fn create_num<T: H5Type + Copy>(
    g: &Group,
    name: &str,
    n: usize,
    chunk: usize,
    comp: Compression,
) -> Result<(hdf5::Dataset, usize)> {
    let ch = chunk.min(n).max(1);
    let mut b = g.new_dataset::<T>().shape(n..).chunk(ch);
    b = match comp {
        Compression::Blosc => b.blosc_zstd(5, hdf5::filters::BloscShuffle::Byte),
        Compression::Gzip => b.deflate(1),
        Compression::None => b,
    };
    Ok((b.create(name)?, ch))
}

/// Writes a 1-D dataset front to back in pieces of any size, sending HDF5 only
/// whole multiples of the chunk size (except at the end), so no chunk is
/// compressed twice.
struct SeqWriter<T: H5Type + Copy> {
    ds: hdf5::Dataset,
    n: usize,
    pos: usize,
    step: usize,
    buf: Vec<T>,
}
impl<T: H5Type + Copy> SeqWriter<T> {
    fn new(g: &Group, name: &str, n: usize, chunk: usize, comp: Compression) -> Result<Self> {
        let (ds, ch) = create_num::<T>(g, name, n, chunk, comp)?;
        Ok(SeqWriter { ds, n, pos: 0, step: ch * 16, buf: Vec::new() })
    }
    fn put(&mut self, v: &[T]) -> Result<()> {
        if !v.is_empty() {
            self.ds.write_slice(aview1(v), self.pos..self.pos + v.len())?;
            self.pos += v.len();
        }
        Ok(())
    }
    fn push(&mut self, mut v: &[T]) -> Result<()> {
        while !v.is_empty() {
            if self.buf.is_empty() && v.len() >= self.step {
                let k = self.step;
                self.put(&v[..k])?;
                v = &v[k..];
                continue;
            }
            let take = (self.step - self.buf.len()).min(v.len());
            self.buf.extend_from_slice(&v[..take]);
            v = &v[take..];
            if self.buf.len() == self.step {
                let b = std::mem::take(&mut self.buf);
                self.put(&b)?;
            }
        }
        Ok(())
    }
    fn finish(mut self) -> Result<hdf5::Dataset> {
        let b = std::mem::take(&mut self.buf);
        self.put(&b)?;
        if self.pos != self.n {
            bail!("internal error: wrote {} of {} elements", self.pos, self.n);
        }
        Ok(self.ds)
    }
}

fn write_num<T: H5Type + Copy>(
    g: &Group,
    name: &str,
    data: &[T],
    chunk: usize,
    comp: Compression,
) -> Result<hdf5::Dataset> {
    let mut w = SeqWriter::<T>::new(g, name, data.len(), chunk, comp)?;
    w.push(data)?;
    w.finish()
}

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

/// Sort each row (local offsets `off`, len rows+1) by (position, length).
fn sort_rows(ix: &mut [i64], dt: &mut [u32], off: &[usize]) {
    let (pi, pd) = (SyncPtr(ix.as_mut_ptr()), SyncPtr(dt.as_mut_ptr()));
    (0..off.len().saturating_sub(1)).into_par_iter().for_each(|i| {
        let (a, b) = (off[i], off[i + 1]);
        let (ix, dt) = unsafe {
            let (pi, pd) = (pi, pd);
            (std::slice::from_raw_parts_mut(pi.0.add(a), b - a), std::slice::from_raw_parts_mut(pd.0.add(a), b - a))
        };
        if !(1..ix.len()).all(|k| (ix[k - 1], dt[k - 1]) <= (ix[k], dt[k])) {
            let mut v: Vec<(i64, u32)> = ix.iter().copied().zip(dt.iter().copied()).collect();
            v.sort_unstable();
            for (k, (x, d)) in v.into_iter().enumerate() {
                ix[k] = x;
                dt[k] = d;
            }
        }
    });
}

fn write_str_array(g: &Group, name: &str, v: &[String], deflate: bool) -> Result<hdf5::Dataset> {
    let a: Vec<VarLenUnicode> = v.iter().map(|s| vs(s)).collect();
    let mut b = g.new_dataset::<VarLenUnicode>().shape(a.len()..).chunk(a.len().max(1));
    if deflate {
        b = b.deflate(3);
    }
    let ds = b.create(name)?;
    if !a.is_empty() {
        ds.write_slice(aview1(&a), 0..a.len())?;
    }
    Ok(ds)
}

// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct Stats {
    uniq: u64,
    tot: u64,
    mito: u64,
}
impl Stats {
    #[inline]
    fn add(&mut self, count: u64, mito: bool) {
        self.uniq += 1;
        self.tot += count;
        self.mito += mito as u64;
    }
    fn merge(&mut self, o: &Stats) {
        self.uniq += o.uniq;
        self.tot += o.tot;
        self.mito += o.mito;
    }
}

/// Default output: the input's file name with .h5ad, in the current directory.
/// Generic 10x names (fragments.tsv.gz) get the sample folder name in front,
/// e.g. SAMPLE/outs/fragments.tsv.gz -> SAMPLE_fragments.h5ad.
fn default_output(input: &Path) -> PathBuf {
    let mut name = input.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    for ext in [".gz", ".bgz", ".bgzf"] {
        if let Some(n) = name.strip_suffix(ext) {
            name = n.to_string();
            break;
        }
    }
    for ext in [".tsv", ".txt", ".bed"] {
        if let Some(n) = name.strip_suffix(ext) {
            name = n.to_string();
            break;
        }
    }
    if name == "fragments" || name == "atac_fragments" {
        let abs = std::fs::canonicalize(input).unwrap_or_else(|_| input.to_path_buf());
        if let Some(sample) = abs
            .ancestors()
            .skip(1)
            .filter_map(|a| a.file_name())
            .map(|a| a.to_string_lossy().into_owned())
            .find(|a| a != "outs")
        {
            name = format!("{sample}_{name}");
        }
    }
    if name.is_empty() {
        name = "fragments".into();
    }
    PathBuf::from(format!("{name}.h5ad"))
}

fn partial_path(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(".partial");
    PathBuf::from(s)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ALLOW_MISSING_EOF.store(args.allow_missing_eof, Ordering::Relaxed);
    if let Some(kb) = args.read_chunk_kb {
        TARGET_CHUNK.store((kb as usize) << 10, Ordering::Relaxed);
    }
    let out_path = args.output.clone().unwrap_or_else(|| default_output(&args.fragments));
    if out_path.exists() && !args.force {
        bail!("{} already exists; choose another --output or add --force to overwrite it", out_path.display());
    }
    let tmp = partial_path(&out_path);
    // Claim the output now: fails at once if it can't be written, and if another
    // job is already writing it (its .partial exists). --force takes over a stale one.
    if args.force {
        let _ = std::fs::remove_file(&tmp);
    }
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => bail!(
            "{} exists: another frag2snap job may be writing {}. If none is running \
             (e.g. a job was killed), delete it or rerun with --force.",
            tmp.display(),
            out_path.display()
        ),
        Err(e) => return Err(e).with_context(|| format!("cannot write the output file {}", tmp.display())),
    }
    eprintln!("output: {}", out_path.display());
    let r = run(args, out_path);
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

fn run(args: Args, out_path: PathBuf) -> Result<()> {
    let threads = args.threads.map(|t| t as usize).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let t_all = Instant::now();

    let genome = read_genome(&args.chrom_sizes, &args.chrm)?;
    let ncol: u64 = genome.lengths.iter().sum();

    // ---------------- pass 1: per-barcode stats ----------------
    let t = Instant::now();
    eprintln!("pass 1/2: counting fragments per barcode ({threads} threads)");
    let chk = Checker::default();
    let nstates = threads;
    let mut stats: Vec<(Vec<u8>, Stats)>;
    if let Some(wl) = &args.whitelist {
        let mut bcs: Vec<Vec<u8>> = BufReader::new(File::open(wl).with_context(|| format!("opening {}", wl.display()))?)
            .lines()
            .map(|l| l.map(|s| s.trim().as_bytes().to_vec()))
            .collect::<std::io::Result<_>>()?;
        bcs.retain(|b| !b.is_empty());
        bcs.sort();
        bcs.dedup();
        let wmap: FxHashMap<&[u8], u32> = bcs.iter().enumerate().map(|(i, b)| (b.as_slice(), i as u32)).collect();
        eprintln!("  whitelist: {} barcodes", bcs.len());
        let mut st: Vec<(ChromCache, Vec<Stats>)> =
            (0..nstates).map(|_| (ChromCache::new(&genome), vec![Stats::default(); bcs.len()])).collect();
        for_each_line(&args.fragments, &mut st, "pass 1", |(cc, s), line| {
            if let Some((fr, ci)) = accept(line, cc, &chk) {
                if let Some(&id) = wmap.get(fr.barcode) {
                    s[id as usize].add(fr.count, ci.mito);
                }
            }
        })?;
        let mut tot = vec![Stats::default(); bcs.len()];
        for (_, s) in &st {
            for (a, b) in tot.iter_mut().zip(s) {
                a.merge(b);
            }
        }
        drop(st);
        stats = bcs.into_iter().zip(tot).filter(|(_, s)| s.uniq > 0).collect();
    } else {
        let mut st: Vec<(ChromCache, FxHashMap<Box<[u8]>, Stats>)> =
            (0..nstates).map(|_| (ChromCache::new(&genome), FxHashMap::default())).collect();
        for_each_line(&args.fragments, &mut st, "pass 1", |(cc, m), line| {
            if let Some((fr, ci)) = accept(line, cc, &chk) {
                match m.get_mut(fr.barcode) {
                    Some(s) => s.add(fr.count, ci.mito),
                    None => {
                        let mut s = Stats::default();
                        s.add(fr.count, ci.mito);
                        m.insert(fr.barcode.into(), s);
                    }
                }
            }
        })?;
        // merge thread-local maps
        let mut it = st.into_iter().map(|(_, m)| m);
        let mut all = it.next().unwrap_or_default();
        for m in it {
            for (k, v) in m {
                all.entry(k).or_default().merge(&v);
            }
        }
        stats = all.into_iter().map(|(k, v)| (k.into_vec(), v)).collect();
    }
    chk.check()?;
    let n_seen = stats.len();
    stats.retain(|(_, s)| s.uniq - s.mito >= args.min_fragments);
    stats.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let ncell = stats.len();
    let mut indptr: Vec<i64> = Vec::with_capacity(ncell + 1);
    indptr.push(0);
    for (_, s) in &stats {
        indptr.push(indptr.last().unwrap() + s.uniq as i64);
    }
    let nnz = *indptr.last().unwrap() as usize;
    eprintln!(
        "  {} barcodes seen, {} cells kept (>= {} fragments), {} fragments to store  [{:.1}s]",
        n_seen,
        ncell,
        args.min_fragments,
        nnz,
        t.elapsed().as_secs_f64()
    );
    if ncell == 0 {
        // SnapATAC2 writes an AnnData with nothing but its empty top-level groups.
        eprintln!("warning: no cells passed the filters; writing an empty h5ad, as SnapATAC2 does");
        let tmp_out = partial_path(&out_path);
        let f = hdf5::File::create(&tmp_out).with_context(|| format!("creating {}", tmp_out.display()))?;
        for g in ["layers", "obsm", "obsp", "uns", "varm", "varp"] {
            dict_group(&f, g)?;
        }
        f.close()?;
        std::fs::rename(&tmp_out, &out_path)?;
        eprintln!("done: 0 cells in {:.1}s", t_all.elapsed().as_secs_f64());
        return Ok(());
    }

    // ---------------- decide RAM vs disk ----------------
    let need = nnz as u64 * 12;
    let budget = memory_budget();
    eprintln!(
        "  working arrays need {:.1} GB; memory available to this job: {:.1} GB",
        need as f64 / 1e9,
        budget as f64 / 1e9
    );
    let spill = match args.arrays {
        Arrays::Ram => false,
        Arrays::Disk => true,
        Arrays::Auto => need > budget / 10 * 6,
    };

    // ---------------- h5ad: everything except the fragment arrays ----------------
    hdf5::filters::blosc_set_nthreads(threads.min(255) as u8);
    let tmp_out = partial_path(&out_path);
    let f = hdf5::File::create(&tmp_out).with_context(|| format!("creating {}", tmp_out.display()))?;
    for g in ["layers", "obsp", "varm", "varp"] {
        dict_group(&f, g)?;
    }
    let obs = f.create_group("obs")?;
    enc(&obs, "dataframe", "0.2.0")?;
    sattr(&obs, "_index", "index")?;
    sattr_arr(&obs, "column-order", &["n_fragment", "frac_dup", "frac_mito"])?;
    let names: Vec<String> = stats.iter().map(|(b, _)| String::from_utf8_lossy(b).into_owned()).collect();
    let ds = write_str_array(&obs, "index", &names, true)?;
    enc(&ds, "string-array", "0.2.0")?;
    sattr(&ds, "index_type", "list")?;
    let nf: Vec<u64> = stats.iter().map(|(_, s)| s.uniq - s.mito).collect();
    let fd: Vec<f64> = stats.iter().map(|(_, s)| 1.0 - s.uniq as f64 / s.tot as f64).collect();
    let fm: Vec<f64> = stats.iter().map(|(_, s)| s.mito as f64 / s.uniq as f64).collect();
    let obs_chunk = ncell.max(1);
    for ds in [
        write_num(&obs, "n_fragment", &nf, obs_chunk, args.compression)?,
        write_num(&obs, "frac_dup", &fd, obs_chunk, args.compression)?,
        write_num(&obs, "frac_mito", &fm, obs_chunk, args.compression)?,
    ] {
        enc(&ds, "array", "0.2.0")?;
    }
    let obsm = dict_group(&f, "obsm")?;
    let fp = obsm.create_group("fragment_paired")?;
    enc(&fp, "csr_matrix", "0.1.0")?;
    sattr(&fp, "h5sparse_format", "csr")?;
    fp.new_attr::<i64>().shape(2).create("shape")?.write(aview1(&[ncell as i64, ncol as i64]))?;
    write_num(&fp, "indptr", &indptr, indptr.len(), args.compression)?;
    let uns = dict_group(&f, "uns")?;
    let rs = uns.create_group("reference_sequences")?;
    enc(&rs, "dataframe", "0.2.0")?;
    sattr(&rs, "_index", "index")?;
    sattr_arr(&rs, "column-order", &["reference_seq_name", "reference_seq_length"])?;
    let ridx: Vec<String> = (0..genome.names.len()).map(|i| i.to_string()).collect();
    let ds = write_str_array(&rs, "index", &ridx, false)?;
    enc(&ds, "string-array", "0.2.0")?;
    sattr(&ds, "index_type", "range")?;
    ds.new_attr::<u64>().create("start")?.write_scalar(&0u64)?;
    ds.new_attr::<u64>().create("end")?.write_scalar(&(genome.names.len() as u64))?;
    let ds = write_str_array(&rs, "reference_seq_name", &genome.names, false)?;
    enc(&ds, "string-array", "0.2.0")?;
    let ds = write_num(&rs, "reference_seq_length", &genome.lengths, genome.lengths.len(), Compression::None)?;
    enc(&ds, "array", "0.2.0")?;
    let mut w_ix = SeqWriter::<i64>::new(&fp, "indices", nnz, args.chunk_size, args.compression)?;
    let mut w_dt = SeqWriter::<u32>::new(&fp, "data", nnz, args.chunk_size, args.compression)?;

    let cmap: FxHashMap<&[u8], u32> =
        stats.iter().enumerate().map(|(i, (b, _))| (b.as_slice(), i as u32)).collect();

    if !spill {
        // ---------------- RAM: scatter straight into the CSR arrays ----------------
        let t = Instant::now();
        let indices: Buf<i64> = Buf::new(nnz, None, "indices")?;
        let data: Buf<u32> = Buf::new(nnz, None, "data")?;
        let cursor: Vec<AtomicU64> = indptr[..ncell].iter().map(|&x| AtomicU64::new(x as u64)).collect();
        let overflow = std::sync::atomic::AtomicBool::new(false);
        let chk2 = Checker::default();
        eprintln!("pass 2/2: writing fragments into cell rows (in memory)");
        let mut st: Vec<ChromCache> = (0..nstates).map(|_| ChromCache::new(&genome)).collect();
        for_each_line(&args.fragments, &mut st, "pass 2", |cc, line| {
            if let Some((fr, ci)) = accept(line, cc, &chk2) {
                if let Some(&id) = cmap.get(fr.barcode) {
                    let p = cursor[id as usize].fetch_add(1, Ordering::Relaxed) as usize;
                    // Never write past the row counted in pass 1 (input changed?)
                    if p < indptr[id as usize + 1] as usize {
                        unsafe {
                            indices.write(p, (ci.offset + fr.start) as i64);
                            data.write(p, (fr.end - fr.start) as u32);
                        }
                    } else {
                        overflow.store(true, Ordering::Relaxed);
                    }
                }
            }
        })?;
        if overflow.load(Ordering::Relaxed) {
            bail!("input changed between passes (more fragments in pass 2 than pass 1)");
        }
        for (i, c) in cursor.iter().enumerate() {
            if c.load(Ordering::Relaxed) != indptr[i + 1] as u64 {
                bail!("input changed between passes (cell {i} row count mismatch)");
            }
        }
        eprintln!("  scatter done [{:.1}s]", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let off: Vec<usize> = indptr.iter().map(|&x| x as usize).collect();
        let (ix, dt) = unsafe { (indices.range_mut(0, nnz), data.range_mut(0, nnz)) };
        sort_rows(ix, dt, &off);
        eprintln!("  rows sorted [{:.1}s]", t.elapsed().as_secs_f64());
        let t = Instant::now();
        eprintln!("writing {}", out_path.display());
        w_ix.push(indices.as_slice())?;
        w_dt.push(data.as_slice())?;
        eprintln!("  fragments written [{:.1}s]", t.elapsed().as_secs_f64());
    } else {
        // ---------------- disk: bucket by cell group, sequential I/O only ----------------
        // Cells are split into contiguous groups small enough to sort in memory.
        // Pass 2 appends each fragment (16 bytes) to its group's temp file; then
        // each group is loaded, placed into rows, sorted and written in order.
        let dir: PathBuf = args.tempdir.clone().unwrap_or_else(|| {
            out_path.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf).unwrap_or_else(|| ".".into())
        });
        let group_bytes: u64 = match args.group_mb {
            Some(m) => m << 20,
            None => (budget / 4).clamp(256 << 20, 8 << 30),
        };
        let max_n = (group_bytes / 28).max(1) as i64; // 16 B record + 12 B arrays per fragment
        let mut gstart: Vec<usize> = vec![0];
        for i in 0..ncell {
            let g0 = *gstart.last().unwrap();
            if i > g0 && indptr[i + 1] - indptr[g0] > max_n {
                gstart.push(i);
            }
        }
        gstart.push(ncell);
        let ngroup = gstart.len() - 1;
        let mut cell_group = vec![0u32; ncell];
        for k in 0..ngroup {
            for c in gstart[k]..gstart[k + 1] {
                cell_group[c] = k as u32;
            }
        }
        eprintln!(
            "  disk mode: {} cell groups of <= {:.1} GB; temp files ({:.1} GB) in {}",
            ngroup,
            group_bytes as f64 / 1e9,
            nnz as f64 * 16.0 / 1e9,
            dir.display()
        );
        struct TempFiles(Vec<PathBuf>);
        impl Drop for TempFiles {
            fn drop(&mut self) {
                for p in &self.0 {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        let paths = TempFiles(
            (0..ngroup).map(|k| dir.join(format!(".frag2snap.{}.g{k}.tmp", std::process::id()))).collect(),
        );
        let files: Vec<Mutex<std::io::BufWriter<File>>> = paths
            .0
            .iter()
            .map(|p| -> Result<_> {
                let f = File::create(p).with_context(|| format!("creating temp file {}", p.display()))?;
                Ok(Mutex::new(std::io::BufWriter::with_capacity(4 << 20, f)))
            })
            .collect::<Result<_>>()?;
        let bufcap: usize =
            ((budget / 8 / (nstates as u64 * ngroup as u64).max(1)) as usize).clamp(64 << 10, 1 << 20);
        let err: Mutex<Option<String>> = Mutex::new(None);
        let flush = |k: usize, b: &mut Vec<u8>| {
            if let Err(e) = files[k].lock().unwrap().write_all(b) {
                err.lock().unwrap().get_or_insert_with(|| format!("writing temp file (disk full?): {e}"));
            }
            b.clear();
        };

        let t = Instant::now();
        let chk2 = Checker::default();
        eprintln!("pass 2/2: bucketing fragments by cell group");
        let mut st: Vec<(ChromCache, Vec<Vec<u8>>)> =
            (0..nstates).map(|_| (ChromCache::new(&genome), vec![Vec::new(); ngroup])).collect();
        for_each_line(&args.fragments, &mut st, "pass 2", |(cc, bufs), line| {
            if let Some((fr, ci)) = accept(line, cc, &chk2) {
                {
                    if let Some(&id) = cmap.get(fr.barcode) {
                        let k = cell_group[id as usize] as usize;
                        let b = &mut bufs[k];
                        b.extend_from_slice(&id.to_le_bytes());
                        b.extend_from_slice(&((fr.end - fr.start) as u32).to_le_bytes());
                        b.extend_from_slice(&((ci.offset + fr.start) as i64).to_le_bytes());
                        if b.len() >= bufcap {
                            flush(k, b);
                        }
                    }
                }
            }
        })?;
        for (_, bufs) in st.iter_mut() {
            for (k, b) in bufs.iter_mut().enumerate() {
                if !b.is_empty() {
                    flush(k, b);
                }
            }
        }
        drop(st);
        for m in files {
            m.into_inner().unwrap().flush().context("writing temp file (disk full?)")?;
        }
        if let Some(e) = err.into_inner().unwrap() {
            bail!(e);
        }
        eprintln!("  bucketing done [{:.1}s]", t.elapsed().as_secs_f64());

        let t = Instant::now();
        eprintln!("writing {}", out_path.display());
        let mut last = Instant::now();
        for k in 0..ngroup {
            let (c0, c1) = (gstart[k], gstart[k + 1]);
            let (a, b) = (indptr[c0] as usize, indptr[c1] as usize);
            let n = b - a;
            let rec = std::fs::read(&paths.0[k]).with_context(|| format!("reading {}", paths.0[k].display()))?;
            let _ = std::fs::remove_file(&paths.0[k]);
            if rec.len() != n * 16 {
                bail!("input changed between passes (group {k}: {} vs {} fragments)", rec.len() / 16, n);
            }
            let mut ix = vec![0i64; n];
            let mut dt = vec![0u32; n];
            let cursor: Vec<AtomicU64> = (c0..c1).map(|c| AtomicU64::new((indptr[c] as usize - a) as u64)).collect();
            let (pi, pd) = (SyncPtr(ix.as_mut_ptr()), SyncPtr(dt.as_mut_ptr()));
            let bad = std::sync::atomic::AtomicBool::new(false);
            rec.par_chunks(16 << 16).for_each(|chunk| {
                let (pi, pd) = (pi, pd);
                for r in chunk.chunks_exact(16) {
                    let id = u32::from_le_bytes(r[0..4].try_into().unwrap()) as usize;
                    let len = u32::from_le_bytes(r[4..8].try_into().unwrap());
                    let pos = i64::from_le_bytes(r[8..16].try_into().unwrap());
                    if id < c0 || id >= c1 {
                        bad.store(true, Ordering::Relaxed);
                        continue;
                    }
                    let p = cursor[id - c0].fetch_add(1, Ordering::Relaxed) as usize;
                    if p >= indptr[id + 1] as usize - a {
                        bad.store(true, Ordering::Relaxed);
                        continue;
                    }
                    unsafe {
                        *pi.0.add(p) = pos;
                        *pd.0.add(p) = len;
                    }
                }
            });
            drop(rec);
            if bad.load(Ordering::Relaxed)
                || (c0..c1).any(|c| cursor[c - c0].load(Ordering::Relaxed) != (indptr[c + 1] as usize - a) as u64)
            {
                bail!("input changed between passes (group {k} row count mismatch)");
            }
            let off: Vec<usize> = indptr[c0..=c1].iter().map(|&x| x as usize - a).collect();
            sort_rows(&mut ix, &mut dt, &off);
            w_ix.push(&ix)?;
            w_dt.push(&dt)?;
            if last.elapsed().as_secs_f64() > 10.0 || k + 1 == ngroup {
                last = Instant::now();
                eprintln!("  [write] group {}/{} ({:.1}%)", k + 1, ngroup, 100.0 * b as f64 / nnz.max(1) as f64);
            }
        }
        eprintln!("  groups sorted and written [{:.1}s]", t.elapsed().as_secs_f64());
    }
    w_ix.finish()?;
    w_dt.finish()?;
    f.close()?;
    std::fs::rename(&tmp_out, &out_path)?;
    eprintln!("done: {} cells, {} fragments in {:.1}s", ncell, nnz, t_all.elapsed().as_secs_f64());
    Ok(())
}
