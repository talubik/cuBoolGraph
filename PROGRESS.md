# Progress

Updated: 2026-12-21

## Diagnose seven GPU/MDB cardinality differences (2026-12-21)

- Matched GPU `query_line` to original IDs via the exact 567-row input file.
  Counts agree for 560 rows; mismatches are 142, 152, 216, 405, 431, 446, 650.
  No execution/kernel/query semantics were changed by this investigation.
- MDB documents a deliberate deviation: unbound `?s P* ?o` enumerates roots
  with outgoing P edges rather than every graph node:
  https://github.com/MillenniumDB/MillenniumDB/wiki/SPARQL-Implementation-Status
  This explains the empty-path domain discrepancies for 142, 152, 405, 650.
  For 142 the counts reconcile exactly: GPU = 91,601,734 + 80,821;
  MDB = 70,281 + 80,821. The GPU log independently reports 70,281 P1376
  forward roots. For 405 MDB returns exactly the 2,528,769 P279 forward
  roots reported by GPU, while GPU returns identity over its full domain.
  For 650 P650 is missing, so its closure is identity in the GPU domain;
  MDB's unbound root enumeration yields no candidates. For 152 the nullable
  P25*/P22* expression likewise includes identity for every GPU vertex;
  MDB's rewritten two-path join enumerates a restricted domain.
- 431 and 446 are a genuine SPARQL compatibility gap in our benchmark's
  missing-fixed-vertex shortcut: it returns 0 before epsilon acceptance is
  considered. SPARQL ZeroOrMorePath for a bound term includes that term even
  if it is absent from the graph (ALP includes the starting term).
  Reference: https://www.w3.org/TR/sparql11-query/#defn_evalZeroOrMorePath
  The current graph-domain-only RPQ contract differs here. Additionally,
  safe-all ID 446 still contains QQ3231690 whereas the original input has
  Q3231690; both measured engines received QQ3231690, so that typo alone
  does not explain their 0-versus-1 difference. Do not repair only one side.
- 216 remains unresolved on the remote snapshot: GPU 149 vs MDB 153.
  MDB's saved plan reports 30 intermediate suffix vertices. Its complete
  query is not nullable because the initial P1050 edge is mandatory, so
  adding a global identity is not a justified fix. Need independent raw-
  matrix evaluation and the differing named results before assigning blame.
- Built eight deterministic random 8-vertex fixtures under
  `/tmp/rpq-seven-diagnostic-sqIDrP`. Independently computed relation
  A (C B*)*, testing all eight target vertices and the reverse equivalent:
  256 exact-pair checks on CPU and 256 on real GPU passed for NFA/min-DFA.
  These checks do not prove the remote CUDA/data result 149 is correct.
- Added `scripts/check_q216_reference.cpp`, a dependency-free CPU reference
  reading only raw P1050/P31/P279 Matrix Market files and one-based vertex
  mappings. Reverse reachability tracks iteration-boundary versus interior
  P279* positions; it exports unique zero-based IDs and original names.
  No cuBool, project RPQ parser or DFA minimizer is used. It needs roughly
  2 GB RAM on the server graph and parses each matrix twice; not a benchmark.
  Compiled with `c++ -std=c++17 -O2 -Wall -Wextra -Werror
  scripts/check_q216_reference.cpp -o /tmp/check-q216-reference-20261221`.
  All 64 fixture/target answers matched the independent relation oracle.
  Remote command:
  `/tmp/check-q216-reference-20261221 /mnt/jblab2-disk/Georgiy/la-rpq/Experiments/Datasets/Wikidata/wikidata-mm Q194101 > q216-reference.tsv 2> q216-reference.log`.
  The real server matrices are not present locally, so this command has
  not been executed against that snapshot. No speedup/correctness claim
  for all 567 queries follows from these diagnostic tests.
- `make check BACKEND=cpu JOBS=4` passed; log
  `/tmp/cuboolgraph-seven-differences-check-20261221.log` (GPU-specific cases
  skipped in this CPU invocation). `git diff --check` passed.

## Exclude observed MDB crash queries (2026-12-21)

- Subsequently, at the user's request, also removed timeout IDs 201, 208
  and 419 from the same MDB file. It now contains 567 queries; original IDs
  are preserved. These three are timeout exclusions, not server crashes.
- At the user's request, removed all 73 distinct query IDs reported as
  `server_crash` in `wiki-distinct-recovery.console.log` from
  `wikidata-sparql-queries-mdb-safe-all.txt`. The file now has 570 queries,
  with original IDs/expressions/order preserved. ID 119 was already excluded.
  The original `wikidata-sparql-queries.txt` remains unchanged.
- Checked that no logged crash ID remains. Timeout IDs 201, 208 and 419
  remain intentionally: timeouts are not classified as crashes. These can
  still make subsequent runs slow. Exclusions reflect this partial run,
  not a guarantee of success for every remaining query or a fix for MDB.
- No benchmark rerun; comparisons must use the same filtered ID subset on
  both engines and report the excluded crashes separately.

## MDB harness crash recovery (2026-12-20)

- `bench_new` defaults to `--restart-on-crash` (opt out with
  `--no-restart-on-crash`). It preserves a `server_crash` attempt with no
  cardinality/timing, reaps the old server, starts the same command, waits
  for readiness and continues with the next query. Assertion-log detection
  handles the interval before abort/core dumping completes. Client deadlines
  likewise trigger a restart, retaining `client_timeout`. Failed startup
  aborts safely with partial artifacts; a failed attempt is not retried
  immediately, but subsequent workload passes still attempt that ID.
- Logs are appended, not replaced. CSV records `server_generation` and
  `first_after_restart`; summaries count successful measured first-after-
  restart requests. Restart startup is outside query timing, no extra warmup
  is silently added. Partial results still produce a nonzero exit status.
  DISTINCT/query semantics and MDB sources are unchanged; ID 120 is retained.
- `python3 -B scripts/check_mdb_bench.py`: **20 passed, 1 skipped** (optional
  historical `_new.txt` workload is absent). Recovery tests simulate exited
  servers, assertion-before-exit, client deadlines, opt-out and failed restart;
  check continuation, retained artifacts, no false zero answers, cold markers
  and partial summaries. Prepare-only tests now use the original workload
  with explicit independent semantics instead of requiring `_new.txt`.
- No live MDB/Wikidata run was performed locally; remote validation remains.
- `make check BACKEND=cpu JOBS=4`: passed, including small cardinality smoke,
  79 staged cases and 32 diagonal count-only cases. Log:
  `/tmp/cuboolgraph-mdb-recovery-check-20261220.log`. This is CPU validation,
  not GPU/MDB validation. `git diff --check` passed.

## Exclude MDB query 119 after reported server crash (2026-12-20)

- Removed only ID 119 from `wikidata-sparql-queries-mdb-safe-all.txt` at
  the user's request after the remote MDB run reported the temporary-page
  assertion `new_info.logical_size >= new_info.real_size`. Other query IDs
  are unchanged. This is a workload exclusion, not an MDB fix; report 119
  as a server error/excluded case, not a zero answer. Verified neighboring
  IDs 118 and 120 remain and ID 119 is absent; no benchmark was rerun.

## Preserve original SPARQL endpoint names with DISTINCT (2026-12-20)

- At the user's request, `bench_new` now defaults to
  `--query-mode distinct --endpoint-semantics sparql`. It preserves input
  endpoint variable names and constants rather than always renaming them.
  Repeated endpoints such as `?x1 E ?x1` constrain source=target; the inner
  DISTINCT projects ?x1 once, not an invalid duplicate projection. Different
  variables remain independent; con-con still counts 0/1 via DISTINCT 1.
- Historical independent-slot behavior remains explicit via
  `--endpoint-semantics independent`, for comparison with the old GPU
  all-pairs contract. The manifest records endpoint semantics and original
  same-variable query IDs. No input query files or GPU implementation were
  changed. The normalized `_new.txt` cannot restore names already replaced
  with ?src/?dst: use the original file for original SPARQL semantics.
- ANY WALKS remains optional, obeys the selected endpoint-name semantics,
  and avoids collision of its witness variable with endpoint variables.
  This does not turn it into a pure endpoint-only implementation.
- `python3 -B scripts/check_mdb_bench.py`: **19 tests passed**. Added checks
  for same-name diagonal constraints, unchanged different names/constrained
  endpoints, unique projection, witness-name collisions and CLI defaults /
  explicit independent compatibility on original q117.
- Prepared all 660 original queries without running MDB and checked all
  generated bodies against original names, constants and expressions:

  ```bash
  python3 -B bench_new unused-bin unused-db wikidata-sparql-queries.txt --query-mode distinct --endpoint-semantics sparql --prepare-only --results /tmp/mdb-original-distinct-20261220
  ```

- `make check BACKEND=cpu JOBS=4` passed: 22 GoogleTests, **7 CUDA-only
  cases skipped**, small cardinality smoke, 42 staged rows and 19 harness
  tests. Log: `/tmp/cuboolgraph-mdb-sparql-names-check-20261220.log`.
  No new MDB/GPU run or timing claim. Existing DISTINCT buffer-manager
  crash remains unresolved; test original q117 separately before a full run.
  Its diagonal answer must not be compared to 22,842,638 historical GPU
  all-pairs as if they were the same query. Commands updated in
  `docs/mdb-benchmark.md`.

## Explicit ANY WALKS benchmark mode and scientific timers (2026-12-19)

- Added `bench_new --query-mode any-walks`: generate a direct COUNT(*) over
  `source ANY WALKS ((E) AS ?__rpq_path) target`, without a DISTINCT subselect.
  The original RPQ expression and independent endpoint slots are preserved;
  all four endpoint kinds are covered by generation tests. The witness is
  not returned, but MDB may still maintain it internally: no claim of zero
  path overhead. The default remains `--query-mode distinct` for backwards
  compatibility. The manifest now records the mode and witness caveat.
- Timing parser now handles scientific notation, e.g. the user's
  `Execution duration : 1.40351e+06 ms`; non-finite durations are rejected.
  Old time/duration labels, explicit units and duplicate-timer checks remain.
- User-provided old-server q117 ANY WALKS log: completed with 22,842,638
  solutions entering COUNT, matching the historical GPU cardinality;
  execution 1,403,510 ms, no warmup, one run. Plan uses UnfixedComposite and
  Any::BFSEnum, not LeapfrogJoin/DistinctHash. This is a user-run cardinality
  observation, NOT a new local measurement or exact-pair verification.
  The DISTINCT/temp-page assertion itself is not fixed.
- `python3 -B scripts/check_mdb_bench.py`: **16 tests passed**, including
  both query modes, all endpoint shapes, scientific timings, mode manifest,
  default compatibility and a mocked ANY WALKS lifecycle. Offline preparation
  and inspection of all 644 queries verified unchanged expressions and no
  external DISTINCT; no MDB execution occurred locally:

  ```bash
  python3 -B bench_new unused-bin unused-db wikidata-sparql-queries-mdb-safe-all_new.txt --query-mode any-walks --prepare-only --results /tmp/mdb-any-walks-20261219
  ```

- `make check BACKEND=cpu JOBS=4` passed: 22 GoogleTests, **7 CUDA-only
  tests skipped**, small cardinality smoke, 42 staged rows and the 16 wrapper
  tests. Log: `/tmp/cuboolgraph-mdb-any-walks-check-20261219.log`.
  `git diff --check` passed. No CUDA/RPQ algorithm changes or speedup claims.
- Updated `docs/mdb-benchmark.md` with the explicit mode, exact command for
  old server/base, witness/timing caveats and known old/new database-format
  incompatibility. Next: copy bench_new to the server, first check other
  endpoint kinds, then q117 with captured COUNT stdout. Do not mix the legacy
  database with the unified fresh executable or treat old no-DISTINCT bag
  counts (38,363,506 for q117) as unique-pair results.

## Support the rebuilt unified MDB executable (2026-12-19)

- The user-provided fresh-build help identifies `mdb server DB`, not the
  old standalone `mdb-server DB`. A symlink alone cannot adapt the missing
  subcommand or renamed flags.
- `bench_new` now supports `--server-cli auto|unified|legacy`. Auto prefers
  an existing `mdb` executable; unified invokes `mdb server`, `--browser false`,
  explicit port 1234 and disables timestamp/category log prefixes. It does
  not pass unsupported `--tensor-buffer`, `--no-browser` or `--path-mode`.
  Legacy invocation remains available. Unified tensor/private/versioned
  buffers and path strategy use that build's defaults, explicitly recorded
  in the manifest; this is NOT claimed to match historical memory settings.
- `python3 -B scripts/check_mdb_bench.py`: **13 tests passed**, including
  selection and argument generation for both server interfaces. The unified
  server is on jblab2 and has not been executed locally; start with q1 and
  then retry q117. The original assertion remains unresolved.

## MDB 1.1.1 duration-label fix (2026-12-19)

- The user's real q1 artifacts confirm nested DISTINCT is accepted and
  COUNT returns 6; the wrapper rejected only the timing labels. MDB emits
  `Optimizer duration` / `Execution duration`, not `... time`.
- Updated the now-renamed `bench_new` timing parser to accept both formats;
  kept explicit units and duplicate-timer rejection. Preserved the user's
  rename of the normalized workload to
  `wikidata-sparql-queries-mdb-safe-all_new.txt`; updated tests/docs paths.
- `python3 -B scripts/check_mdb_bench.py`: **12 tests passed**, including
  the real 1.1.1 label format. Offline replay of all four saved q1 responses
  and per-run server logs now parses answer and both timers successfully.
  Existing artifacts were not rewritten; no new MDB/GPU execution occurred.
- Rerun on the server after copying the corrected `bench_new`, with a new
  results directory (e.g. `--results wiki-endpoints-q1-fixed`). Existing
  q1 CSV statuses describe the old parser and remain unchanged.

## MDB endpoint-set benchmark normalization (2026-12-19)

- Updated the provided `wikidata-sparql-queries-mdb-safe-all.txt` (644 rows):
  variable source/target slots are now independent `?src`/`?dst`, including
  11 formerly repeated-name any-any rows; fixed QQ3231690 to Q3231690 in
  ID 446. All expressions, endpoint kinds, other constants and original
  IDs match the corresponding rows of `wikidata-sparql-queries.txt`.
  The original 660-row file was not changed. This deliberately aligns
  the workload with GPU all-pairs semantics, not SPARQL same-variable diagonal.
- Reworked the supplied `bench` for endpoint-set counts: inner DISTINCT
  over variable endpoints and outer COUNT(*); con-con projects a distinct
  constant to produce 0/1. Aggregate values come from client stdout, not
  the server's number of aggregate rows. Unknown client formats fail closed.
  Stored per-run answers/errors, original IDs, separate warmups, raw timing
  units converted to ms, explicit statuses, measured-only medians and
  nearest-rank p95. Missing timings are not invented. Existing results
  directories are protected against overwrite; source/harness hashes and
  the graph-identity assumption are recorded in a manifest.
- Added `--client`, `--query` (original ID), `--prepare-only`, bounded server
  startup and client deadlines, cleanup on failure, and nonzero exit on
  failed runs or count instability. Kept the supplied server options and
  client `CLIENT QUERY_FILE` interface. Client timeout stops the run to
  avoid overlapping server requests. No RPQ/CUDA algorithm changes.
- Added `docs/mdb-benchmark.md` with commands, same-file GPU comparison,
  ID-vs-line mapping, output formats, and timing caveats. Server Execution
  boundaries and possible database disk I/O remain unverified; do not call
  this a confirmed compute-only MDB measurement yet. Graph equality is
  assumed at the user's request, not demonstrated by index filenames.
- Local checks: `python3 -B scripts/check_mdb_bench.py` passed **11 tests**,
  including all endpoint shapes, unchanged workload languages, aggregate
  parsing, errors/deadlines, independent repeated names, warmup exclusion,
  nearest-rank p95, artifact preservation and a mocked full-run lifecycle.
  Added `make test-mdb-harness` and included it in `make check`.
- `make check BACKEND=cpu JOBS=4` passed: 22 GoogleTests, **7 CUDA-only
  tests skipped**, small cardinality smoke and 42 staged rows. This is not
  GPU validation. Log: `/tmp/cuboolgraph-mdb-harness-check-20261219.log`.
  `git diff --check` passed. No performance measurements were taken.
- Prepared all 644 SPARQL files without MDB using:

  ```bash
  python3 -B bench unused-bin unused-db wikidata-sparql-queries-mdb-safe-all.txt --prepare-only --results /tmp/mdb-endpoints-prepare-20261219
  ```

- **Next required server check:** run one query using the actual MDB 1.1.1
  installation and its `./query` client. Neither is available in this
  checkout, so subquery support, real stdout format and log flush/timer
  behavior have not been integration-tested. Check con-con and any-any
  next, compare counts, then run all 644; do not reuse the old 660-row
  timing totals as a same-workload baseline.

## All 112 FLPQ_Data Wikidata RPQs exactly validated on GPU (2026-12-17)

- Completed all **112/112** published Wikidata RPQ languages from FLPQ_Data
  6.0.0 on the local GTX 1660 SUPER 6 GiB (driver 620.73.04). Each was
  executed as an any-any query on FLPQ_Data's own 92,510,251-vertex domain,
  preserving vertex numbering. No correspondence to the older local
  660-query graph's numbering was assumed.
- Compared actual exported source/destination pairs, not just cardinalities
  or hashes, against every `queries/rpq/N/results.mtx`. Across the 112
  relations there are **847,051,568 pairs** (counted per answer relation):
  **zero missing pairs, zero extra pairs, zero duplicates**, and zero
  duplicate reference entries. No queries were excluded. This does not
  independently validate all original 660 queries, for which complete
  external answers are not available in this publication.
- Preserved durable summaries outside the disposable build directory:
  [CSV](docs/validation/flpq-wikidata-112-2026-12-17.csv) and
  [detailed JSON](docs/validation/flpq-wikidata-112-2026-12-17.json).
  JSON includes reference/query hashes, exact comparison results, commands
  and per-query timings. Detailed raw logs remain in
  `build/flpq-all-gpu-2026-12-17/qNNN/`.
- Full verified archive was extracted into sibling `../FLPQ_Data/wikidata`
  (about 23.5 GB uncompressed). Added `scripts/check_flpq_all.py` to convert
  whitespace concatenation, `_r` and `$`, cache only required matrices in
  one-based loader format, and checkpoint/resume each external query.
  Empty word is represented by closure of a guaranteed-absent sentinel
  relation. The query language and original vertex IDs are preserved.
- Added `scripts/flpq_matrix_tool.cpp`: streaming input conversion and
  native exact pair comparison (packed uint64 pairs, sort/unique/merge).
  At the largest reference of 51,182,202 pairs, two pair vectors require
  about 0.82 GB, rather than multiple Python sets. Comparison checked
  matching/reordered pairs, missing/extra pairs and duplicates on synthetic
  fixtures, and independently reconfirmed the earlier RPQ 7 result.
- Three initial auto-direction runs (external queries **25, 48, 79**)
  returned cuBool status 1: q25/q48 during transpose, q79 during a frontier
  inverted mask. All three passed on retry with **forward-only** batches,
  avoiding simultaneous retention of both matrix orientations. Failure
  logs and retry directions are preserved. Status 1 is a generic cuBool
  error, not by itself proof of a particular allocation failure; no CUDA
  implementation change was made to obtain the successful retries.
- Execution: batches 512, min-DFA, default-enabled single-row fast path,
  no profiling, `--time-scope stages --download-output yes`, zero warmups
  and one measured repetition plus one additional untimed pair-export run.
  These are correctness-run timings, not stable performance medians.
  Successful compute samples sum to 444.488 s; RAM-to-RAM totals sum to
  679.682 s. Neither sum is total validation wall time: conversion, disk
  reads/parsing, export writes, external comparison and failed attempts
  are outside them. Do not compare these 112 samples directly to the old
  660-query benchmark.
- Reproduce / resume (a fresh output directory reruns all queries):

  ```bash
  c++ -O3 -std=c++17 -Wall -Wextra -Werror scripts/flpq_matrix_tool.cpp -o build/flpq_matrix_tool
  python3 -B scripts/check_flpq_all.py --source ../FLPQ_Data/wikidata --output build/flpq-all-gpu-2026-12-17 --backend gpu
  ```

  Initial run log: `/tmp/flpq-all-gpu-2026-12-17-full.log`; retry log:
  `/tmp/flpq-all-gpu-2026-12-17-retries.log`. Successful temporary exported
  TSVs were deleted after exact checking; they are reproducible with
  `--keep-pairs` and a new output directory. Converted inputs and all
  per-query reports remain. Retrying uses one orientation only after a
  cuBool error; it never silently switches to the CPU backend.
- Routine checks: `make check BACKEND=cpu JOBS=4` passed 22 GoogleTests,
  seven CUDA-only skips, 106 legacy smoke rows and 42 staged rows; log
  `/tmp/cuboolgraph-flpq-all-check.log`. These skips are not GPU validation;
  all 112 external-reference runs explicitly required GPU and their logs
  identify GTX 1660 SUPER. All min-DFA builds completed without fallback.

## Nontrivial external closure validation passed: P17*/P17 (2026-12-17)

- Extracted `wikidata/graph/P17.mtx` and `wikidata/queries/rpq/7/` from
  the verified sibling FLPQ_Data archive. This is local workload query 144,
  `?s ((<P17>)*/<P17>) ?t`, external RPQ 7. Original domain 92,510,251
  preserved; input coordinates alone were changed from zero- to one-based.
- P17 contains 13,993,590 edges. The independent published answer contains
  14,551,333 unique pairs (557,743 more than the edge count), so this is not
  the absent-label/identity shortcut of RPQ 6.
- Executed reverse batches of 512 locally on GTX 1660 SUPER 6 GiB, driver
  620.73.04, default-enabled single-row fast path, profiling disabled.
  Both NFA and min-DFA (six states / 16 transitions to two / two) passed
  exact external-reference comparison: **14,551,333 exported unique pairs,
  zero missing pairs, zero extra pairs, zero duplicates in each run**.
  One warmup, three measured repetitions, plus a separate untimed export
  run for each automaton. No full-size CPU execution was attempted here.
- Same-machine/same-query measured medians in milliseconds:

  | Automaton | Complete compute | Upload/build API | Download API | RAM-to-RAM total |
  | --- | ---: | ---: | ---: | ---: |
  | NFA | 1837.175 | 1310.184 | 47.548 | 3309.885 |
  | min-DFA | 426.186 | 1331.283 | 53.968 | 1937.947 |

  Min-DFA compute is 4.31x faster and staged total 1.71x faster in this
  paired run. These are medians, not general workload-wide speedups.
  Compute includes final union/cardinality; total additionally includes
  build/upload, transpose, plan, extraction, mapping and cleanup. Disk
  reads/parsing, export writes and external comparison are excluded.
  Build/download are cuBool API times, not pure PCIe copy times.
- Reproduce with a new output directory:
  `python3 scripts/check_flpq_q7.py --source ../FLPQ_Data/wikidata --output build/flpq-q7-gpu-2026-12-17 --backend gpu`.
  The helper uses streamed coordinate conversion and GNU sort (128 MiB
  sort buffer) plus a merge comparison, not Python sets of 14.5M pairs.
  It preserves logs, exported TSVs, sorted lossless pair encodings and
  `comparison.json` in that output directory (about 1.2 GiB).
- Reference SHA-256:
  `f904781a9edf5d069ac81726f1a78b345ea300307a2efc0931b8e3710666a660`.
  P17 matrix SHA-256:
  `b94d366b0f4a7674ff7622a84b64a41d07b19b2911f519843103ade25f74022f`.
- Verification: comparator self-check passed matching/reordered pairs,
  missing/extra pairs and duplicate detection. `make check BACKEND=cpu
  JOBS=4` passed 22 GoogleTests (seven CUDA-only skips), 106 legacy smoke
  rows and 42 staged rows; log `/tmp/cuboolgraph-flpq-q7-check.log`.
  External GPU runs above did execute CUDA; skipped routine tests are not
  counted as CUDA validation. No forward full-size RPQ 7 run was made.

## External FLPQ_Data exact-pair GPU validation passed (2026-12-17)

- Added `scripts/check_flpq_q6.py`: reproducibly converts the extracted
  external P767 matrix from zero-based coordinates to the loader's one-based
  coordinates, preserving all 92,510,251 vertex IDs/domain positions. No
  endpoint name mapping is needed for this any-any query. The script checks
  the external query text and the equality of P767 with its external answer
  before using this reduced fixture; no full graph is uploaded.
- Ran local GPU batches of 512, forward NFA and reverse min-DFA, one warmup
  and three measured repetitions per configuration, staged timings plus a
  separate export run. GTX 1660 SUPER 6 GiB, driver 620.73.04, default-enabled
  single-row fast path. GPU backend was explicitly required (no CPU fallback).
- Both exported relations match **every pair** of external
  `wikidata/queries/rpq/6/results.mtx`: 39,152 rows, 39,152 unique pairs,
  zero missing pairs, zero extra pairs, zero duplicates in each configuration.
  External reference SHA-256:
  `a4eab1f8a7ff79adc8c138cefe7197377ddb25598beaf0153f5f8201b7944386`.
  This is actual execution on FLPQ_Data numbering, NOT a renumbering of the
  previously uploaded result from the user's different graph.
- Exact reproduction command (the output directory must not already exist):
  `python3 scripts/check_flpq_q6.py --source ../FLPQ_Data/wikidata --output build/flpq-q6-gpu-2026-12-17 --backend gpu`.
  Machine-readable pair differences, commands and timings are in
  `build/flpq-q6-gpu-2026-12-17/comparison.json`; TSVs and raw benchmark
  CSV/logs are alongside it. Build outputs are ignored by git.
- Also passed both configurations on the sequential cuBool CPU backend:
  `python3 scripts/check_flpq_q6.py --source ../FLPQ_Data/wikidata --output build/flpq-q6-cpu-2026-12-17 --backend cpu`.
  Both CPU relations likewise have zero missing/extra pairs and duplicates;
  details in `build/flpq-q6-cpu-2026-12-17/comparison.json`.
  `make check BACKEND=cpu JOBS=4` passed 22 GoogleTests (seven CUDA-only
  skips), 106 legacy smoke rows and 42 staged rows; log:
  `/tmp/cuboolgraph-flpq-q6-check.log`. No CUDA test coverage is claimed
  from those skipped tests; the external GPU runs above did execute CUDA.
- Limitation: this query's P1647 relation is absent, so the answer is P767.
  It validates external pair identity, export, original-ID restoration and
  forward/reverse execution, but NOT nontrivial closure. No speedup claim is
  made from this correctness run. A separate nontrivial reference query
  (local 144 / FLPQ rpq/7, P17*/P17) has now passed as recorded above.

## FLPQ_Data external reference downloaded (2026-12-17)

- Downloaded version 6.0.0 Wikidata archive to the sibling directory
  `/home/shamil/praktika_autumn/FLPQ_Data/wikidata.tar.gz` (5,485,330,850 bytes).
  SHA-256 verified against the official registry:
  `c3b8367a2692aaf17800a1d9ff7a8ded4c1bdd88e4999a643d324ad1106539e2`.
  Source: `https://cfpq-data.storage.yandexcloud.net/6.0.0/graph/wikidata.tar.gz`.
- Extracted only `wikidata/queries/rpq/6/`, `wikidata/graph/P767.mtx`,
  `wikidata/README.md` and `wikidata/queries/README.md`; the rest remains
  compressed. Extraction command:
  `tar -xzf ../FLPQ_Data/wikidata.tar.gz -C ../FLPQ_Data --no-same-owner --no-same-permissions wikidata/queries/rpq/6 wikidata/graph/P767.mtx wikidata/README.md wikidata/queries/README.md`.
- External RPQ 6 is `((P1647)* P767)` and its reference contains 39,152
  unique pairs, exactly equal to the published FLPQ_Data P767 relation.
  The uploaded local `query-143.tsv` also has 39,152 unique pairs and
  matches the uploaded local P767 matrix after converting one-based indices.
- Direct comparison against external `results.mtx` yields zero intersecting
  numeric pairs (39,152 entries on each side). This is NOT a semantic
  correctness verdict: the graph domains differ and the archive README
  specifies dense vertex IDs in numeric Q order, while a correspondence
  to the user's graph has not been established. Full external pair
  validation remains pending name-based mapping or execution on the
  FLPQ_Data matrices themselves. Do not report the local P767 check as
  an exact match to the external reference.

## Full answer export (2026-12-17)

- Added `--output-pairs DIR` for `--time-scope stages`: exports each query to
  `DIR/query-N.tsv` with `source`/`target` columns and zero-based original
  graph vertex IDs. Use `vertices.txt` (one-based IDs) to map these to names
  before comparing with another graph's numbering.
- Export streams restored batch/vector and shortcut/identity pairs in one
  extra run after all timed repetitions; disk output is never part of the
  reported measurements. No full relation is retained in RAM. The extra
  run's count/checksum must match the measured answer before its temporary
  file is renamed. Existing files are not overwritten.
- The 42-row staged integration test now compares every exported pair to
  exact expected sets, checks no duplicates, and checks overwrite refusal.
  Covers forward/reverse/inverse traversal, all endpoint kinds, NFA/DFA,
  multiple batches, empty answers and isolated identity roots.
- Verified: `make check BACKEND=cpu JOBS=4` (22 tests passed, seven GPU-only
  skips) and `make check BACKEND=gpu JOBS=4` (29 passed, no skips, outside
  sandbox), with all 106 legacy smoke rows and 42 staged rows per backend.
  Logs: `/tmp/cuboolgraph-pairs-{cpu,gpu}-check.log`.
- Wikidata exact-pair comparison is still pending. Selected local query 143
  (`P1647*/P767`, previous count 39,152) can be exported by adding
  `--query 143 --output-pairs wikidata-pairs` to the staged command.
  No new large-graph run or external FLPQ_Data pair comparison was performed.

## Separate benchmark stages (2026-12-15)

- Added opt-in `--time-scope stages --download-output yes` for auto,
  vectors, batches and supported matrix queries. Legacy compute/query timer
  boundaries and CSV column positions remain unchanged.
- Required graph matrices are parsed once into host COO per query, outside
  repetitions. Every warmup and measured repetition rebuilds backend graph
  matrices from RAM. Separate columns report build/upload, transposition,
  plan/source selection, complete answer computation (including final-state
  union/projection/cardinality), runner output allocation, answer extraction,
  pair restoration/checksum, cleanup and an independent RAM-to-RAM total.
  Disk reads/parsing and CSV/log writes are outside that total. Automaton
  compilation and backend initialization remain separate setup costs.
- Build/extract timings are cuBool API wall times, not pure PCIe transfer
  times: CPU CSR construction and CSR-to-pairs expansion occur inside cuBool.
  Payload-byte fields are logical API payloads, not measured bus traffic.
  See [benchmark-stages.md](docs/benchmark-stages.md).
- Every measured repetition records raw `stage_run` data and checks answer
  cardinality/checksum consistency. Stages uses ordinary median and
  nearest-rank p95; legacy percentile behavior is deliberately unchanged.
  Known identity pairs are materialized/consumed on CPU in bounded chunks;
  batch pairs are extracted and restored without retaining the whole relation.
- Added exact-pair mapping GoogleTests and a stdlib Python smoke test with
  42 result rows / 126 measured repetitions per backend. It covers NFA/DFA,
  all endpoint kinds, forward/reverse/inverse traversal, multiple batches,
  isolated identity vertices, missing labels/endpoints and rejected options.
  `make smoke` now also runs this staged check.
- Verification: `make check BACKEND=cpu JOBS=4` passed 22 GoogleTests with
  seven CUDA-only skips, all 106 legacy smoke rows and all 42 staged rows.
  `make check BACKEND=gpu JOBS=4` passed all 29 GoogleTests without skips,
  all 106 legacy smoke rows and all 42 staged rows on GTX 1660 SUPER 6 GiB,
  driver 620.73.04 (outside the device-hiding sandbox). Logs:
  `/tmp/cuboolgraph-stages-cpu-check.log`,
  `/tmp/cuboolgraph-stages-gpu-check.log`.
  No large-graph benchmark or speedup claim is part of this change.
- Remaining: instrument cuBool itself if pure copy/kernel timing is needed;
  integrate compatible FLPQ_Data queries and independent exact-pair oracles.
  No FLPQ_Data graphs were downloaded or validated in this implementation.

## Current state

- GPU RPQ supports fixed-endpoint queries and batched `any-any` queries.
- Query 8 on the full RPQBench graph uses reverse batches of 512. The last
  comparable three-run median in `docs/profiling.md` improved from 23.551 s
  to 11.897 s after sharing a `partOf` multiplication across source states.
- A diagnostic one-run SpGEMM profile found `count_nz` dominant: about 8.13 s
  of the 165 `partOf` products, mostly gathering and sorting large-row
  candidates. Of 76,391 nonempty input rows, 67,723 have one nonzero.
- A completed per-row profile found one-nonzero rows contribute 7,904,802,367
  of 9,174,069,984 output pairs (86.2%). A direct-row-copy path in nsparse
  is enabled by default for eligible sparse-frontier products. On the GTX
  1660 SUPER, the final-dispatch three-run query-8 median is 4.721 s versus
  10.705 s with `NSPARSE_SINGLE_ROW_FASTPATH=0` (2.27x). Both runs used
  `make bench-q8`: reverse batches of 512, query-scope timing, no full output
  download, one warmup, three repetitions.
- Routine verification is `make check`; `make bench-q8` and `make profile-q8`
  opt in to the much larger graph.

## Harness verification (2026-10-15)

- `make check`: passed. The 12 GoogleTest tests passed, and all 82 small-query
  executions across GPU `matrix`, `vectors`, and `batches` matched expected
  cardinalities.
- `make smoke BACKEND=cpu`: passed the same 82 small-query executions.
- `make bench-q8` and `make profile-q8` are available but were not rerun as
  part of harness verification; the documented full-graph timings above remain
  the last comparable measurements.

## Fast-path verification (2026-10-23)

- Added exact-pair GPU tests for mixed input rows and an all-single-row input;
  `make check` passed with 14 GoogleTest tests and all small GPU cases.
- All ten full-graph `any-any` answer cardinalities matched the baseline in
  one pass with `--batch-size 512 --batch-direction auto --warmup 0 --repeat 1
  --time-scope query --download-output no`. Sum of query times: 18.344 s
  baseline and 11.953 s opt-in fast path. This is not an end-to-end process
  time or a median. Query 8 also matched all 150 batch cardinalities.
- Full answer pairs were not downloaded or compared on the large graph;
  correctness evidence there is cardinality plus the targeted exact-pair tests.

## Default-dispatch validation (2026-10-23)

- No second independent large graph was available. The script
  `bash scripts/derive_half_partof_graph.sh` generated a temporary graph that
  keeps every second `partOf` edge; it shares vertices and other labels with
  `rpqbench-mm`. Query 8 returned 4,786,909,807 pairs in both variants.
  Reproduce with `derived_graph=$(bash scripts/derive_half_partof_graph.sh)`,
  then `make bench-q8 BENCH_GRAPH="$derived_graph"` and
  `NSPARSE_SINGLE_ROW_FASTPATH=0 make bench-q8 BENCH_GRAPH="$derived_graph"`.
  Median with the final default dispatch: 2.608 s; with fast path disabled:
  5.964 s (reverse batches of 512, query timer, no pair download, one warmup,
  three repetitions). This is a derived-workload check, not independent data.
- The final dispatch uses the fast path only for an empty accumulation, at
  least one million right-hand entries, at most 4096 left rows, average left
  occupancy at most two, and single-entry rows representing at least half
  the left operand's nonzeros. `NSPARSE_SINGLE_ROW_FASTPATH=0` opts out.
- `make check` passed with 15 tests and all small GPU cases, including exact
  pair tests for mixed, all-single and no-single inputs. All ten full-graph
  `any-any` cardinalities matched with default dispatch and the disabled
  baseline in one pass. Sum of query times: 12.074 s default, 18.344 s
  disabled; these are single-pass sums, not medians or process runtimes.

## Repeated full-graph measurements (2026-11-01)

- Machine: NVIDIA GeForce GTX 1660 SUPER (6 GiB), driver 595.91.07; Release
  build. The single-row fast path was enabled by default. No profiling was
  enabled. GPU clocks were not locked and the desktop shared the GPU.
- Graph: `rpqbench-mm`. All 10 `any-any` queries used `batches`, batch size
  512, automatic direction, query-scope timing, no output download, one
  warmup, five measured repetitions per query. The table gives the median
  time and answer cardinality. The sum of per-query medians is 12.210 s; it
  is not an end-to-end process time. Query 8 selected reverse direction.

| Query line | Direction | Median, ms | P95, ms | Pairs |
|---:|:---|---:|---:|---:|
| 1 | forward | 198.372 | 205.088 | 24,365,793 |
| 2 | forward | 2,189.563 | 2,190.904 | 24,366,341 |
| 3 | forward | 16.166 | 16.225 | 4,981,437 |
| 4 | reverse | 17.249 | 17.296 | 56 |
| 5 | forward | 15.998 | 16.000 | 294 |
| 6 | reverse | 2,491.904 | 2,492.759 | 54,422,720 |
| 7 | reverse | 12.721 | 12.740 | 5,324,526 |
| 8 | reverse | 4,723.493 | 4,726.209 | 9,174,069,984 |
| 9 | reverse | 9.975 | 10.532 | 3,290 |
| 10 | forward | 2,534.758 | 2,542.175 | 11,171,933 |

- All 18 `con-any` and 18 `any-con` queries used `vectors`, compute-scope
  timing, no output download, one warmup and five measured repetitions. The
  medians below exclude query-plan setup, graph load/upload and answer
  counting. Sums of per-query medians: 53.257 ms (`con-any`) and 22.013 ms
  (`any-con`); these sums are not process times.

| Query line | con-any median, ms | con-any answers | any-con median, ms | any-con answers |
|---:|---:|---:|---:|---:|
| 1 | 0.056 | 0 | 0.791 | 2 |
| 2 | 0.755 | 1,062 | 0.746 | 1 |
| 3 | 0.314 | 0 | 1.125 | 1 |
| 4 | 0.651 | 0 | 0.504 | 0 |
| 5 | 0.396 | 2 | 0.153 | 1 |
| 6 | 1.869 | 5 | 0.152 | 1 |
| 7 | 0.609 | 0 | 0.049 | 0 |
| 8 | 0.609 | 0 | 0.049 | 0 |
| 9 | 0.741 | 2 | 6.242 | 23,322 |
| 10 | 8.795 | 2,106 | 6.196 | 23,322 |
| 11 | 2.015 | 82 | 0.164 | 0 |
| 12 | 2.037 | 82 | 0.164 | 0 |
| 13 | 15.448 | 62,594 | 2.985 | 0 |
| 14 | 15.236 | 63,094 | 0.750 | 0 |
| 15 | 0.914 | 0 | 1.448 | 0 |
| 16 | 0.916 | 0 | 0.166 | 0 |
| 17 | 0.948 | 1 | 0.165 | 0 |
| 18 | 0.948 | 2 | 0.164 | 0 |

- Cardinalities of all 10 `any-any` queries matched a separate one-pass run
  with `NSPARSE_SINGLE_ROW_FASTPATH=0`; all 36 fixed-endpoint cardinalities
  matched a separate one-pass `matrix` engine run. These checks compare counts,
  not full pair sets. `testdata/cases/*/expected.txt` describes the **small**
  `testdata/graph`; it must not be used as a correctness oracle for
  `rpqbench-mm`. The first `any-any` invocation included that file and
  printed `correct=no` for precisely this dataset mismatch; subsequent
  control runs omitted `--expected`.
- Reproduction commands (the initial `any-any` timing also supplied the
  small-graph `--expected` file, which only affected printed comparisons):

  ```bash
  build/benchmark/rpq_bench --graph rpqbench-mm --queries testdata/cases/any-any/queries.txt --backend gpu --engine batches --batch-size 512 --batch-direction auto --time-scope query --download-output no --warmup 1 --repeat 5
  build/benchmark/rpq_bench --graph rpqbench-mm --queries testdata/cases/con-any/queries.txt --backend gpu --engine vectors --time-scope compute --download-output no --warmup 1 --repeat 5
  build/benchmark/rpq_bench --graph rpqbench-mm --queries testdata/cases/any-con/queries.txt --backend gpu --engine vectors --time-scope compute --download-output no --warmup 1 --repeat 5
  env NSPARSE_SINGLE_ROW_FASTPATH=0 build/benchmark/rpq_bench --graph rpqbench-mm --queries testdata/cases/any-any/queries.txt --backend gpu --engine batches --batch-size 512 --batch-direction auto --time-scope query --download-output no --warmup 0 --repeat 1
  build/benchmark/rpq_bench --graph rpqbench-mm --queries testdata/cases/con-any/queries.txt --backend gpu --engine matrix --download-output no --warmup 0 --repeat 1
  build/benchmark/rpq_bench --graph rpqbench-mm --queries testdata/cases/any-con/queries.txt --backend gpu --engine matrix --download-output no --warmup 0 --repeat 1
  ```

## Four-workload batch profile (2026-11-01)

- Fixed a diagnostic bug: `cudaDeviceSynchronize()` was wrapped in `assert`,
  and Release builds compile assertions out. `--profile-batches yes` now
  actually synchronizes and reports CUDA errors. The update phase also reports
  separate `update_nvals`, `update_mask`, and `update_add` times. Historical
  batch phase timings collected in Release before this fix should be treated
  as unsynchronized diagnostics, not precise phase attribution.
- One profiled run per query, no warmup, default single-row fast path,
  `rpqbench-mm`, GPU batches of 512, automatic direction, query-scope timer,
  no output download. Profiling adds synchronization; **do not compare these
  wall times with the unprofiled medians above**. All four cardinalities
  matched the repeated run.

| Query | Batches | MxM calls | Profiled query, ms | Dominant synchronized phases, ms |
|---:|---:|---:|---:|:---|
| 2 | 560 | 4,488 | 2,405.570 | label 2: 1,028.250; label 4: 632.763 |
| 6 | 11 | 370 | 2,643.005 | label 4: 864.159; label 3: 680.084; update: 1,087.199 |
| 8 | 150 | 1,872 | 4,950.498 | `partOf` (label 7): 2,836.349; update: 721.156 |
| 10 | 561 | 7,192 | 2,576.523 | label 6: 816.034; label 9: 768.688 |

- Query 8's 165 `partOf` MxM calls used 2,394.250 ms, with 415.788 ms in
  scatter; within its update phase, reachable union was 620.024 ms and mask
  98.450 ms. The large multiplication remains the first optimization target.
- Query 6's update breaks down into 535.562 ms mask, 550.826 ms reachable
  union and 0.673 ms cardinality checks. It generated 414,626,744 pairs but
  admitted 256,487,410 new state-vertex pairs. Optimizing only SpGEMM would
  leave substantial mask/union work.
- Queries 2 and 10 process 560 and 561 batches, respectively. Query 10 makes
  44,274 scatter unions; its update phase is only 138.078 ms. Their cost is
  spread over many small MxM and scatter operations rather than one giant
  product. These observations suggest investigating launch/operation overhead
  separately from the query-8 large-row path.
- Reproduce one profile with `QUERY` set to 2, 6, 8 or 10:

  ```bash
  build/benchmark/rpq_bench --graph rpqbench-mm --queries testdata/cases/any-any/queries.txt --backend gpu --engine batches --batch-size 512 --batch-direction auto --query "$QUERY" --time-scope query --download-output no --warmup 0 --repeat 1 --profile-batches yes
  ```

- `make check` passed after the profiler fix: 15 GoogleTest tests and all
  small GPU RPQBench cases. No algorithmic optimization was applied in this
  profiling step.
- A non-profiled `make bench-q8` after the diagnostic changes returned
  9,174,069,984 pairs with a 4.752 s median (one warmup, three repetitions,
  reverse batches of 512). This is close to the 4.723 s five-run median above;
  it is a consistency check, not a new speedup claim.

## Review verification (2026-11-09)

The findings below record the state *before* the remediation in the next
section; the failure and missing GPU coverage have since been addressed.

- Reviewed the current uncommitted changes in this repository and in
  `deps/cuBool`; implementation files were not changed during review.
- `make check`: Release build succeeded and all 15 GoogleTest tests passed.
  The GPU smoke stage failed with `CUDA synchronization failed: no
  CUDA-capable device is detected`. cuBool silently selects its CPU fallback
  for `cuBool_Initialize(CUBOOL_HINT_NO)`, so the passing GPU-named and
  SpGEMM tests in this environment do **not** validate CUDA kernels.
- `make smoke BACKEND=cpu`: passed all 82 small-query executions, each with
  the required expected cardinality and `correct=yes`.
- An additional temporary CPU harness, `/tmp/cuboolgraph-review-rpq`, compared
  exact per-state batch pairs and vector sets with an independent product-graph
  BFS for 1,000 deterministic random NFAs (seed 20261109). Forward/reverse
  traversal, inverted labels, multiple or empty start-state sets, and shuffled
  batch roots passed. Its source is `/tmp/cuboolgraph-review-rpq.cpp`, outside
  the repository; this is review evidence, not a permanent regression test.
- A temporary failure-injection harness, `/tmp/cuboolgraph-review-error`,
  overrides `cuBool_MxM` to return `CUBOOL_STATUS_MEM_OP_FAILED`. The Release
  batch API returned normally with zero final-state pairs instead of reporting
  the failure: cuBool status checks use assertions compiled out by `NDEBUG`.
  Source: `/tmp/cuboolgraph-review-error.cpp`. Runtime error propagation and
  exception-safe resource cleanup remain necessary in the new RPQ functions.
- Remaining verification: run CUDA tests on an available GPU after explicitly
  checking `cuBool_DeviceCaps::cudaSupported`; strengthen the coalescing test
  with distinct simultaneously active state frontiers (the current two-start
  test initializes identical frontiers); check the large-row regression against
  exact expected columns, beyond cardinality/order/uniqueness. GPU sparse/dense
  VxM branches and allocator-cache behavior were inspected but not executed on
  a GPU in this review. No full-graph benchmark or new speedup claim was made.
- The benchmark percentile helper selects `floor(p * (n - 1))`: with three
  runs its reported p95 is the middle sample. Choose and document a percentile
  convention before interpreting these small-sample tail statistics.

## Review remediation (2026-11-09)

- All RPQ engines now check cuBool statuses at runtime, including matrix and
  vector creation, graph operations, cardinality queries and start-element
  insertion. Temporary matrices/vectors are freed by scope guards if an
  operation throws; successful calls transfer only their answer handles to
  the caller. Invalid state/vertex indices now throw rather than relying on
  Release-disabled assertions. The original `/tmp/cuboolgraph-review-error`
  failure-injection binary now prints `Propagated error: batch graph MxM failed
  with cuBool status 4` instead of returning zero answer pairs. A permanent
  CPU regression forces a dimension-related MxM failure in Release and checks
  the operation-specific exception.
- GPU-specific batch and SpGEMM tests now inspect
  `cuBool_GetDeviceCaps(...).cudaSupported`. Without a CUDA device they are
  explicitly skipped, not passed as GPU tests. `rpq_bench --backend gpu` now
  fails if cuBool selected CPU fallback; its exit code was verified as 1 in
  the no-GPU sandbox. `make check` on the accessible GTX 1660 SUPER passed:
  16 GoogleTest tests (none skipped) and every small GPU RPQBench case.
  `make smoke BACKEND=cpu` also passed all 82 small-query executions.
- The coalescing regression now reaches the shared transition with two
  *different* active state frontiers, `{1}` and `{2}`, and checks both unique
  answer pairs `(0,3)` and `(0,4)`. The large-row SpGEMM regression compares
  all 5,000 exact expected column indices, not only size/order/uniqueness.
- `make bench-q8` after the safety changes: default single-row fast path,
  reverse batches of 512 on `rpqbench-mm`, query-scope timing, no pair
  download, no profiling, one warmup and three measured repetitions, GTX 1660
  SUPER: median 4.742 s and 9,174,069,984 pairs. The previous comparable
  median was 4.752 s; this is a consistency check, not a speedup claim.
- The no-GPU skip test used
  `build/tests/cuboolgraph_tests --gtest_filter=CuBoolSpGEMM.*:RPQSourceBatch.Gpu*`:
  all six CUDA-specific cases reported `SKIPPED`. The final GPU verification
  command was `make check`; the full-graph check was `make bench-q8`.

## Next work

- The repeated full-graph `any-any` medians identify queries 8, 10, 6 and 2
  as the dominant costs (4.723 s, 2.535 s, 2.492 s and 2.190 s). The profile
  above shows different bottlenecks; choose a targeted experiment and use
  ordinary A/B medians plus correctness checks to evaluate it. Do not infer a
  process-level speedup from the sum of per-query medians.
- Validate the default dispatch on a genuinely independent large graph when
  one becomes available; the derived half-`partOf` graph is not independent.
- If further query-8 speedup is needed, test a sorted two-row merge; two-entry
  rows account for 13.2% of its output. Retain general SpGEMM as fallback.
- Consider adding CTest registration separately if a CTest workflow is needed;
  the current CMake setup only builds the GoogleTest executable.

## Selective benchmark graph loading (2026-11-30)

- The initial implementation loaded only the union of graph labels referenced
  by the selected workload. It retained the original `edges.txt` IDs, so no
  dataset rewriting or label renumbering was required.
- `scripts/check_benchmark.sh` includes a regression graph with the full label
  mapping but only the single matrix needed by its query. A successful smoke
  check proves that unavailable, unused matrix files are not opened.
- `make check BACKEND=cpu JOBS=4` passed: all 10 CPU-applicable GoogleTest
  cases passed, six CUDA-only cases were explicitly skipped, and all 82 small
  benchmark executions returned `correct=yes`. The selective-load regression
  reported `loaded_labels=1/9` despite the other eight matrix files being
  absent.

## Per-query, orientation-aware graph loading (2026-11-30)

- The workload-wide union above was still unsuitable for the 660-query
  Wikidata file because it referenced all 82 labels. `rpq_bench` now loads and
  releases graph matrices inside each query iteration. Peak resident graph
  data is bounded by the labels of one query; repeated labels are deliberately
  reloaded until a later bounded cache is implemented.
- Vector and fixed-direction batch plans retain only the orientations they
  actually use. A forward transition needs `A`, an inverse transition needs
  `A^T`, and whole-query reversal swaps that choice. Direction-auto batches
  retain the union needed to evaluate both candidates. The legacy matrix
  engine still receives both arrays.
- Stderr now emits `graph_loading=per-query` once and a `query_graph` row with
  label/orientation counts plus load and transpose milliseconds for every
  executed query. These times remain outside `median_ms` and `p95_ms`.
- The smoke harness additionally runs two queries using different labels and
  requires two independent `labels=1` loads. The complete CPU smoke passed
  with all 90 result rows reporting `correct=yes`; 16 CPU-applicable
  GoogleTest cases passed and six CUDA-only cases were explicitly skipped.
- Fixed endpoints absent from `vertices.txt` now produce an empty answer row
  (`actual=0`) instead of aborting the whole workload. This is correct because
  a constant outside the graph domain cannot participate in an answer pair,
  including when the regular expression accepts the empty word. The runner
  logs the missing constant and avoids loading matrices for that query.
  Smoke cases cover `con-any`, `any-con`, and `con-con`; the harness also
  rejects any `query_graph` load for these rows.
- First bounded-memory Wikidata run on the RTX 3090 (start with one row by
  appending `--query 1`, then remove it for the complete workload):

  ```bash
  build/benchmark/rpq_bench --graph /mnt/jblab2-disk/Georgiy/la-rpq/Experiments/Datasets/Wikidata/wikidata-mm --queries /mnt/jblab2-disk/Georgiy/la-rpq/Experiments/Datasets/Wikidata/wikidata-sparql-queries.txt --backend gpu --engine auto --batch-size 128 --time-scope compute --download-output no --warmup 0 --repeat 1
  ```

## Full Wikidata query-set implementation plan

The target workload is `wikidata-sparql-queries.txt`: 660 queries consisting
of 107 `con-any`, 479 `any-con`, 68 `any-any` and 6 `con-con` cases. Complete
the following functional work in order before deciding how to load/cache the
82 graph labels used by the whole workload.

1. **Optional path operator `R?` — complete (2026-11-30).** The repetition
   parser now builds an epsilon bypass around `R`, which the existing
   epsilon-removal pass compiles into the epsilon-free NFA. Tests cover the
   empty word, one versus two occurrences, composition, alternation and a
   Wikidata-style chain of optional `P279` transitions. This unblocks the 18
   workload queries containing a postfix `?`.
2. **Inverse labels `^<P...>` — complete (2026-11-30).** Direction is stored
   on each NFA transition and retained by epsilon removal and execution-plan
   construction. Execution selects the graph matrix or its transpose using
   the transition direction together with whole-query reversal. Exact-result
   vector and batch tests cover inverse traversal, reversed endpoints and the
   same graph label used in both directions. The legacy matrix engine rejects
   inverse labels explicitly instead of silently computing the wrong answer.
3. **`con-con` execution — complete (2026-11-30).** Fixed pairs use the
   fixed-source vector formulation and inspect the fixed target in each
   accepting-state result. Cardinality is therefore zero or one without
   materializing unrelated pairs. The smoke workload covers reachable,
   unreachable, empty-path and inverse-path cases.
4. **Per-query automatic engine dispatch — complete (2026-11-30).** The new
   `--engine auto` selects vectors for `con-any`, reversed vectors for
   `any-con`, batches for `any-any`, and the fixed-pair vector path for
   `con-con`. Mixed runs consistently use compute-scope timing. A four-kind
   smoke workload verifies that no endpoint kind is silently omitted, while
   explicit engines remain available for A/B measurements.

All 660 workload rows now parse successfully. Complete-workload correctness and
GPU performance still require the Wikidata graph. Per-query loading is the
first bounded-memory implementation; its repeated I/O and graph construction
must be measured on the RTX 3090 before choosing between workload grouping and
a bounded GPU matrix cache.

Stages 1--4 verification command: `make check BACKEND=cpu JOBS=4`. The final
equivalent split run executed 22 GoogleTest cases: 16 passed and six CUDA-only
cases were explicitly skipped because cuBool selected its CPU backend. The
benchmark smoke executed 93 rows, including `con-con`, mixed `auto` dispatch,
missing fixed endpoints and selective label loading; all 93 returned
`correct=yes`. `git diff --check`
also passed. No GPU correctness or performance claim is made from this run.

## RTX 3090 correctness investigation (2026-12-05)

- Remote `synccheck` reports zero errors while the mixed-row test still
  returns 13 instead of 15 pairs, specifically missing `(2,6)` and `(2,7)`.
  A candidate fix replaces `__activemask()` after divergent traversal in
  `count_nz_pwarp_row` with the fixed mask for the row's complete pwarp group
  and specifies the shuffle width explicitly. This addresses incomplete
  reduction membership; the RTX 3090 result must still be verified. Local
  `make check BACKEND=gpu JOBS=4` after the change passed 22/22 GoogleTests
  without skips and 93/93 benchmark cardinalities on the GTX 1660-class GPU.
  Log: `/tmp/cuboolgraph-pwarp-fix-check.log`.
- The user confirmed that the patched mixed-row exact-pair test, legacy RPQ
  tests, and subsequent full small GPU check also pass on the remote RTX 3090.
- The remote CUDA mixed-row SpGEMM regression returns 13 pairs instead of 15.
  The all-single-row and no-single-row regressions pass independently; all
  18 vector con-any smoke cardinalities also match. Legacy RPQ.Tests still
  fails two configurations with the single-row optimization disabled, so the
  root cause is not yet isolated to fast-path assembly.
- A clean local Release rebuild (`cmake --build build --clean-first --parallel
  4`) followed by `make check BACKEND=gpu JOBS=4` outside the sandbox passed
  all 22 GoogleTests with no skips and all 93 benchmark rows with
  `correct=yes`. Log: `/tmp/cuboolgraph-clean-gpu-check.log`. Build environment:
  CUDA 12.4.131, C++ compiler GCC 15.2.0, NVCC host compiler GCC 13.4.0.
- The mixed-row test now uses a nonfatal cardinality expectation to continue
  to exact-pair comparison and normal cleanup. Legacy RPQ assertions include
  the expected-file path to identify failing configurations. The modified
  tests compile locally; remote CUDA reruns are still required.
- Local GPU access was hidden by the tool sandbox: `/dev/nvidia*` was absent
  and cuBool selected CPU fallback inside it. Outside the sandbox,
  `nvidia-smi` sees the GTX 1660-class 6 GiB GPU, driver 595.99.02. Running
  `./build/tests/cuboolgraph_tests --gtest_brief=1` with elevated tool access
  passed all 22 tests with no skips, including legacy RPQ and mixed-row
  exact-pair SpGEMM. The RTX 3090 failure is not reproduced on this local GPU;
  its cause remains unresolved.

## Missing graph alphabet labels (2026-12-05)

- The remote full Wikidata run stopped on `P273`, which is absent from its
  `edges.txt`. Unknown graph labels now denote empty relations: both automaton
  builders omit their transitions instead of aborting. The runner warns once
  per missing label per query. Missing files for known labels still fail.
- Empty-word acceptance and other branches are preserved. If all transitions
  use missing labels, the answer is either empty or the appropriate identity
  relation. No adjacency matrix is uploaded; any-any identity counts use the
  domain size from a Matrix Market header (or an earlier query's graph size).
- Added 13 smoke cases covering all-missing and mixed-label any-any, fixed endpoints,
  alternation, concatenation, inverse labels, `*`, `+`, and `?`.
- Verification: `make check BACKEND=gpu JOBS=4` passed 22/22 GoogleTests
  without skips and 106/106 benchmark cardinalities on the local GPU.
  `make check BACKEND=cpu JOBS=4` also passed (16 tests, six CUDA-only skips,
  106 correct benchmark rows). Logs: `/tmp/cuboolgraph-missing-label-gpu.log`
  and `/tmp/cuboolgraph-missing-label-cpu.log`. Remote full Wikidata results
  remain unverified.

## Optional minimized DFA execution (2026-12-07)

- Added `src/rpq_automaton.cpp`: reachable subset construction for the
  epsilon-free NFA followed by partition refinement with an implicit sink.
  The sink-equivalent class is removed; empty and epsilon languages are
  handled explicitly. Symbols include both label and inverse direction.
- `--automaton min-dfa` is opt-in for vectors/batches/auto; `nfa` remains the
  default. Reverse execution compiles the reversed NFA independently, then
  sets graph orientation once in the execution plan. Prepared batches carry
  their own compiled start/final states, including when direction is auto.
- State/transition limits (4096/65536, CLI configurable) and internal storage
  and work bounds fall back to the original oriented NFA with a reason in
  stderr. Automaton transformation time is reported separately and excluded
  from query/compute medians; CSV state/transition counts retain input NFA
  sizes, while stderr reports actual compiled sizes.
- The language of query 201 (`P31/P31/P31+`) minimizes from 8 states and
  20 transitions to 4 states and 4 transitions in both directions. No
  Wikidata speedup has been measured yet. Repeated endpoint-variable names
  retain the runner's existing independent-endpoint behavior.
- Verification: 26/26 GoogleTests passed on the local CUDA GPU with no skips,
  including exact-pair comparisons against an independent CPU product-graph
  oracle for NFA/min-DFA in both directions. The original smoke passed all
  106 rows; the min-dfa smoke passed all 70 applicable rows on CPU and GPU.
  A forced one-state limit preserved the four mixed-workload answers and
  reported fallback for both directions. Logs are in
  `/tmp/cuboolgraph-min-dfa-gpu.log`, `/tmp/cuboolgraph-min-dfa-smoke-gpu.log`,
  and `/tmp/cuboolgraph-dfa-fallback.log`.
- Remote A/B command (same query, batch size and compute timer as the
  previous 1182.988 s NFA run; one repetition, no warmup/profiling):

  ```bash
  ./build/benchmark/rpq_bench --graph /mnt/jblab2-disk/Georgiy/la-rpq/Experiments/Datasets/Wikidata/wikidata-mm --queries ./wikidata-sparql-queries.txt --query 201 --backend gpu --engine batches --automaton min-dfa --batch-size 512 --batch-direction reverse --time-scope compute --download-output no --warmup 0 --repeat 1
  ```

## Measurement checklist

Record graph, query line, backend, engine, batch direction/size, timer scope,
warmup/repetitions, GPU/driver, answer cardinality, and whether profiling or
output download was enabled. Keep raw logs outside the repository or in an
explicitly ignored artifact directory.

## Supervisor report and Wikidata result review (2026-12-15)

- Prepared a consolidated Russian report covering the original matrix
  formulation, vector and batch engines, sparse CUDA/memory changes,
  correctness fixes, minimized DFA, measurements and remaining work:
  [Optimization report](docs/rpq-optimization-report-2026-12-15.md).
  The complete report is stored locally in Markdown after the Page link
  proved inaccessible to the user.
- Recomputed the supplied `wikidata-full-dfa-repeat3.csv`: all 660 query
  rows are present; every `actual` matches `wikidata-full-dfa.csv`. The sum
  of per-query medians is 13,551.919574 s, not whole-process runtime.
  Query 208 accounts for 70.19% of that sum. Expected-result fields are
  empty, so this is not an independent full-workload correctness check.
- Documented two pending issues without changing implementation: repeated
  endpoint-variable names are treated as independent endpoints (11 workload
  rows), and `floor(p * (n - 1))` makes three-run p95 equal the median.
- No algorithm changes, new GPU tests, or new performance measurements were
  performed while preparing the report. Historical test/benchmark results
  are labelled as such; existing unrelated worktree changes were preserved.
