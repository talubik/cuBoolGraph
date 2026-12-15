# Progress

Updated: 2026-11-09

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
