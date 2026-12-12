# TrellisRay 0.1.0

## Algorithm

TrellisRay searches protein FASTA on x86-64 CPUs. Both search paths use local Smith–Waterman alignment with BLOSUM62 and affine gap cost `11 + (length - 1)`. The main SIMD kernel advances independent target alignments in parallel. It uses 64 byte-score lanes on AVX-512BW/VBMI and 32 on AVX2. High scores that saturate byte arithmetic are recomputed with integer dynamic programming. A striped single-pair kernel handles groups with few candidates and reverse-query controls.

### Compact databases

An exhaustive BLOSUM62 pass scores every query–target pair. When all queries occur unchanged among the targets and the query count supports a triangular cache, TrellisRay computes each symmetric BLOSUM62 comparison once. It groups targets of similar lengths to minimize SIMD padding.

A query profile is fitted from strong local alignments with sufficient coverage. The inclusion rule adjusts for target length and uses a reversed query as a control for borderline examples. Traceback maps residues to query positions. Samples with near-identical aligned residues are excluded. Each profile row blends a query-residue prior, BLOSUM-derived substitution odds, and the observed aligned residue frequencies. A permissive initial score gate shortlists targets for profile alignment. One additional fitting round can incorporate newly supported examples. Its influence on the final score is bounded.

### Streamed databases

TrellisRay scores query–query comparisons to fit profiles and find related queries. It builds query-side posting lists for six 13-position spaced projections before consuming database batches. The projections preserve two or three bits of a biochemical residue code at selected positions. Four patterns index the original queries and, where available, the fitted consensus or a diverse aligned representative. Two broader patterns cover queries with sparse neighbor support. The index rejects low-diversity words and high-frequency postings.

At a seed match, a packed residue-context test precedes bidirectional ungapped X-drop extension. TrellisRay retains the best supported diagonal per query–target pair and crops a target window around it. It then groups windows by query and aligns them with the original sequence and, when available, its fitted profile. Target batches are released after scoring.

### Ranking and reporting

TrellisRay adjusts alignment scores for target length and caps profile-derived gains relative to the original sequence score. The compact search uses reciprocal hits when a target also occurs unchanged among the queries. A bounded graph of related queries can extend hit lists. A path through one neighbor has score `-log2(2^-edge + 2^-hit) - 0.55` in bits. The second transfer round requires stronger query–query links.

The raw-score conversion uses a BLOSUM62 reference scale with lambda 0.267 and K 0.041. The reported E-value is the number of query residues times the total number of database residues times two raised to the negative ranking bitscore. Both fields are approximate when the score includes a profile, length correction, or transferred evidence.

## Workflow

1. `build.sh` compiles `main.cpp` and the project headers with the local C++17 compiler. The executable is built inside the tool directory.
2. `run.sh <queries.faa> <db.faa> <out.tsv> <threads>` passes the two input FASTA paths, output path, and CPU thread limit to the program. `protein.hpp` reads the first whitespace-delimited header token as the ID and encodes amino acids.
3. `main.cpp` chooses exhaustive search if the database fits in the first batch and reaches EOF there. The batch limits are 32,768 records or 24 Mi residues. Larger inputs use the streamed path and the query-side index in `seed.hpp`.
4. `align.hpp` implements scalar and SIMD alignment plus ungapped extension. `stripe.hpp` implements striped single-pair alignment. `refine.hpp` implements traceback, redundancy filtering, profile construction, and profile seed representatives.
5. `main.cpp` applies length, profile, reciprocal, and query-neighbor scoring, then writes `query<TAB>target<TAB>evalue<TAB>bitscore`. It keeps the best score for each query–target ID pair, sorts each contiguous query block, and writes at most 4,000 hits per query. All search stages run on the CPU.

## References

- Henikoff and Henikoff (1992), amino-acid substitution matrices from protein blocks. [BLOSUM paper](https://doi.org/10.1073/pnas.89.22.10915)
- Smith and Waterman (1981), local alignment, and Gotoh (1982), affine-gap dynamic programming. [Smith and Waterman](https://doi.org/10.1016/0022-2836(81)90087-5), [Gotoh](https://doi.org/10.1016/0022-2836%2882%2990398-9)
- Farrar (2007), striped SIMD layout for single-pair local alignment. [Striped Smith–Waterman](https://doi.org/10.1093/bioinformatics/btl582)
- Roytberg et al. (2009), subset seeds for protein alignment. [On subset seeds](https://pubmed.ncbi.nlm.nih.gov/19644175/)
- Altschul et al. (1997), iterative position-specific protein sequence searches. [Profile search paper](https://doi.org/10.1093/nar/25.17.3389)
- Karlin and Altschul (1990), the relationship between scores and the chance of random matches. [Statistical significance paper](https://doi.org/10.1073/pnas.87.6.2264)
- Frith et al. (2008), discussion of gapped-alignment statistics and BLOSUM62 parameters. [The whole alignment and nothing but the alignment](https://academic.oup.com/nar/article/36/18/5863/1073869)

## Development results

I used the supplied mini FASTA files on an Intel Xeon Gold 6330 allocation with eight logical CPUs. Wall time and peak resident memory were recorded with `/usr/bin/time`. Build time is outside the reported search times. The official scorer read the original 200 queries for every quality measurement in the table. The expanded-query rows include timing for the full search.

| Search | Queries run | Wall s | Peak RSS KiB | Family AUC1 | Superfamily AUC1 | Fold AUC1 | Sensitivity at 1% FDR | Probe hit fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial direct-alignment baseline | 200 | 2.35 | 23,332 | 0.4679 | 0.3019 | 0.1933 | 0.2217 | 0.96 |
| Final compact search | 200 | 1.97 | 44,728 | 0.5774 | 0.3837 | 0.2493 | 0.3110 | 0.24 |
| Final compact all-against-all on the supplied target FASTA | 15,177 | 92.77 | 338,608 | 0.5947 | 0.4015 | 0.2588 | 0.2767 | 0.66 |
| Final streaming path on 6,400 supplied sequences | 6,400 | 9.45 | 420,660 | 0.5364 | 0.3541 | 0.2402 | 0.3898 | 0.26 |

The initial direct-alignment implementation was timed with `/usr/bin/time -f 'wall=%e rss_kib=%M' -o baseline.time search/run.sh ../dev/mini/queries.faa ../dev/mini/db.faa baseline.tsv 8` after building that development snapshot with `search/build.sh`. SIMD byte scoring and fitted profiles increased family AUC1 and reduced wall time on the original mini workload. Peak memory increased. The compact all-against-all run uses a denser query-neighbor graph and additional reciprocal scores for the same 200 scored queries.

### Build and run commands

The commands below were run from `work/`. The 6,400-query input contains the 200 supplied queries followed by distinct records from the supplied target FASTA.

```sh
mkdir -p cold-check
cp search/*.hpp search/*.cpp search/*.sh search/tool.json search/NOTES.md cold-check/
cold-check/build.sh
/usr/bin/time -f 'wall=%e rss_kib=%M' -o verified-mini.time cold-check/run.sh ../dev/mini/queries.faa ../dev/mini/db.faa verified-mini.tsv 8
/usr/bin/time -f 'wall=%e rss_kib=%M' -o verified-all.time cold-check/run.sh ../dev/mini/db.faa ../dev/mini/db.faa verified-all.tsv 8
python - <<'PY'
from pathlib import Path
d=Path('../dev/mini')
seen=set()
with open('mini6200plus200.faa','w') as out:
    for path in ('queries.faa','db.faa'):
        keep=False
        for line in open(d/path):
            if line.startswith('>'):
                ident=line[1:].split()[0]
                keep=ident not in seen and len(seen)<6400
                if keep: seen.add(ident)
            if keep: out.write(line)
PY
g++ -std=c++17 -O3 -march=native -DNDEBUG -pthread -DTR_FORCE_STREAM -DTR_COUNTS search/main.cpp -o verified-stream
/usr/bin/time -f 'wall=%e rss_kib=%M' -o verified-stream.time ./verified-stream mini6200plus200.faa ../dev/mini/db.faa verified-stream.tsv 8
```

### Scorer command

```sh
python - <<'PY'
from pathlib import Path
import runpy

dev = Path("../dev/mini")
scorer = runpy.run_path("../score.py")["score_run"]
queries = {line[1:].split()[0] for line in (dev / "queries.faa").open() if line.startswith(">")}
for name in ("verified-mini", "verified-all", "verified-stream"):
    hits = Path(name + ".tsv")
    wall = float(Path(name + ".time").read_text().split()[0].split("=")[1])
    if name != "verified-mini":
        selected = Path(name + "-original200.tsv")
        with hits.open() as inp, selected.open("w") as out:
            for row in inp:
                if row.split("\t", 1)[0] in queries:
                    out.write(row)
        hits, wall = selected, None
    result = scorer(dev, hits, dev, wall)
    assert not result["failed"], result
    print(name, result)
PY
```

### Other checks

The all-against-all output had 3,143,090 rows and a largest query block of 2,000 rows. The validation walked every output row to check the four columns, membership, unique IDs within each block, contiguous query blocks, finite scores, and descending bitscores. The following development checks exercised the streaming batch boundary and compared CPU thread counts.

```sh
g++ -std=c++17 -O3 -march=native -DNDEBUG -pthread -DTR_FORCE_STREAM -DTR_COUNTS search/main.cpp -o final-stream
/usr/bin/time -f 'wall=%e rss_kib=%M' -o final-stream-mini.time ./final-stream ../dev/mini/queries.faa ../dev/mini/db.faa final-stream-mini.tsv 8
sed 's/constexpr size_t max_records = 32768;/constexpr size_t max_records = 4096;/' search/main.cpp > four-batch-check.cpp
g++ -std=c++17 -O3 -march=native -DNDEBUG -pthread -Isearch four-batch-check.cpp -o four-batch-check
./four-batch-check ../dev/mini/queries.faa ../dev/mini/db.faa four-batch-check.tsv 8
cmp final-stream-mini.tsv four-batch-check.tsv
/usr/bin/time -f 'wall=%e rss_kib=%M' -o final-single.time cold-check/run.sh ../dev/mini/queries.faa ../dev/mini/db.faa final-single.tsv 1
cmp final-mini.tsv final-single.tsv
```

The one-thread compact run took 12.59 seconds. Both byte comparisons passed. A temporary alignment diagnostic (`g++ -std=c++17 -O3 -march=native stripecheck.cpp -o stripecheck` followed by `./stripecheck`) compared striped scores to integer Smith–Waterman scores on 59,600 pairs. It used every supplied query and every 51st record of the supplied target FASTA. All scores agreed.

On the same compact all-against-all inputs, deduplicating graph evidence before merging reduced peak RSS from 1,628,752 KiB to 338,608 KiB. Wall time rose from 88.74 to 92.77 seconds. The output was byte-identical.

## Limits

The streaming search can miss relationships with no retained seed, low ungapped support, or an alignment outside the selected window. Some reported hits derive their ranking evidence entirely from aligned query–query and neighbor–target pairs. Query-neighbor transfer can introduce false hits. Short queries, long insertions, and repetitive or compositionally unusual proteins can be more difficult. Residues outside the 20 standard amino acids are scored as unknown, and indexed words containing unknown residues are skipped. Compact-database queries with no qualifying hit report their best available comparison. A streamed search that would otherwise produce an empty result reports a fallback comparison with the first target.

The E-value calibration for composite scores was not measured because the development protocol supplied only the mini benchmark and its ranking scorer. Timing, peak memory, and quality on the hidden 6.7-million and 30-million target sets were not measured because those data were unavailable. GPU use and utilization were not measured because this implementation and development allocation are CPU-only. No timing or quality comparisons with reference executables were measured during development.
