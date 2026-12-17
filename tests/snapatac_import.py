"""Reference output: snapatac2.pp.import_fragments on the test file."""
import sys
import snapatac2 as snap

inp, out, min_frags, wl = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sizes = dict((l.split()[0], int(l.split()[1])) for l in open(sys.argv[5]) if l.strip())
snap.pp.import_fragments(inp, chrom_sizes=sizes, file=out, sorted_by_barcode=False,
                         min_num_fragments=min_frags, whitelist=None if wl == "-" else wl,
                         tempdir=".").close()
