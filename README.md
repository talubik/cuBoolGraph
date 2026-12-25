# cuBoolGraph
cuBool based graph analysis algorithms

## List of algorithms

regular_path_query - Regular Path Query in terms of Boolean linear algebra

# Run tests
cuBoolGraph supports Linux-based OS (tested on Ubuntu 24.04 and Manjaro 6.19).
For building project are required gcc version 14 and later, CMake with version 3.25 and later, CUDA developing toolkint version 12.0 and later. 

For build and run tests execute commands
```
git submodule update --init --recursive
cmake -B build -DCUBOOL_GRAPH_ENABLE_TESTING=ON
cmake --build build
./build/tests/cuboolgraph_tests
```

For routine development, the root `Makefile` configures tests and the
benchmark together:

```bash
make check                  # build, GoogleTest tests, small RPQBench cases
make test TEST_ARGS='--gtest_filter=RPQSourceBatch.*'
make smoke BACKEND=cpu      # optional CPU small-data check
make bench-q8               # full-graph GPU benchmark; not part of check
make profile-q8             # synchronized profile of the general SpGEMM path
NSPARSE_SINGLE_ROW_FASTPATH=0 make bench-q8  # disable the default fast path
```

`make smoke` checks every expected query cardinality, not only the benchmark
process exit code. The project currently does not register tests with CTest;
use `make test` or `make check`. See `AGENTS.md` for development conventions
and `PROGRESS.md` for current measurements and next experiments.
GPU-specific GoogleTest cases check the selected cuBool backend and report
`SKIPPED` if CUDA was not selected. The runner rejects `--backend gpu` when
cuBool falls back to CPU, so `make check` cannot silently validate GPU smoke
cases on the CPU.

## RPQBench runner

The benchmark runner parses the RPQBench query syntax (`/`, `|`, `*`, `+`, `?`,
inverse labels such as `^<P31>`, and parentheses), builds an epsilon-free NFA
and checks result cardinalities when an `expected.txt` file is supplied.

Build it together with the tests:

```bash
git submodule update --init --recursive
cmake -S . -B build \
  -DCUBOOL_GRAPH_ENABLE_TESTING=ON \
  -DCUBOOL_GRAPH_ENABLE_BENCHMARK=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run the small correctness/performance dataset on GPU:

```bash
./build/benchmark/rpq_bench \
  --backend gpu \
  --graph testdata/graph \
  --queries testdata/cases/con-any/queries.txt \
  --expected testdata/cases/con-any/expected.txt \
  --warmup 3 \
  --repeat 20
```

Use `--backend cpu` for the sequential cuBool backend and `--query N` to select
one 1-based query line. Graph loading, graph transposition and per-query
automaton setup are reported separately from warm-query median and p95 times.

Use `--engine vectors` to run the experimental state-partitioned formulation.
It stores one sparse graph-vertex vector per automaton state and evaluates the
fixed point with `VxM`, vector union, and an inverted vector mask. The default
`--engine matrix` keeps the original matrix-frontier implementation.

By default, `median_ms` measures the compute phase and excludes final answer
counting. Use `--download-output yes` to include final-state projection,
answer counting and GPU-to-CPU transfer, although the extracted pairs are
discarded unless `--time-scope stages --output-pairs DIR` is used. That mode
exports zero-based source/target IDs to `DIR/query-N.tsv` in one extra untimed
run; existing output files are not overwritten. See
[staged benchmark details](docs/benchmark-stages.md). Graph labels are loaded separately for each query and
remain outside `median_ms`. A `query_graph` stderr row reports its label count,
the retained forward/transposed orientations, and their load times. This keeps
the peak graph footprint bounded by one query; repeated labels are not cached
yet. If a fixed source or target is absent from `vertices.txt`, the query has
an empty relation: the runner emits `actual=0`, logs a warning, and skips graph
matrix loading instead of aborting the remaining workload.
Labels absent from `edges.txt` denote empty relations. Their NFA transitions
are omitted while alternatives and empty-word acceptance are preserved. For
example, a missing label under `*` still yields identity pairs. When no known
label remains, the runner computes this result without uploading adjacency
matrices; an all-pairs identity count reads only a matrix header for the graph
domain size. Missing matrix files for labels present in `edges.txt` remain
errors, since they indicate incomplete graph data.

The `matrix` and `vectors` engines benchmark `con-any` and `any-con`.
`con-con` uses the vector engine and tests membership of the fixed target.
`--engine auto` dispatches all four endpoint kinds to vectors, reversed
vectors, batches, or the fixed-pair path as appropriate.
Use `--automaton min-dfa` with `vectors`, `batches`, or `auto` to determinize
and minimize the epsilon-free NFA. The default `--automaton nfa` retains the
original formulation for A/B comparisons. Forward and reversed NFAs are
optimized independently; inverse labels remain separate alphabet symbols.
The limits `--dfa-max-states` (4096) and `--dfa-max-transitions` (65536), plus
internal table/storage/work bounds, cause an explicit per-direction fallback
to the input NFA if exceeded. Transformation time is logged as
`automaton_setup ... ms=...` and is outside both compute/query median timers;
execution-plan construction still follows the selected timing scope.
CSV `states`/`transitions` continue to describe the parsed input NFA; stderr
`automaton` lines report the actual forward/reverse automata and fallbacks.
Run the optimized small-data smoke with:

```bash
bash scripts/check_benchmark.sh ./build/benchmark/rpq_bench gpu min-dfa
```

For `any-any`, use `--engine batches`: it keeps one sparse matrix per
automaton state, with batch roots as rows and current vertices as columns.
When several automaton states feed the same destination on one label, the
batch engine can union their frontiers before one Boolean matrix product.
With `--batch-direction auto` (the default), it compares the number of
eligible roots in both directions and runs the smaller one. Use `forward`
or `reverse` to force a direction for benchmarking. In reverse mode it
traverses transposed graph matrices from accepting states; pair counts stay
the same. Roots without a possible first edge contribute only `(v, v)` when
the query accepts the empty path. The full answer relation is not retained
in memory. For a CPU-`simple`-comparable cardinality measurement, add
`--time-scope query --download-output no`. Then every timed repetition
includes plan construction, direction/source selection, all batches, union of
accepting states, `Nvals`, synchronization and answer cleanup. `setup_ms` is a
diagnostic subset of `median_ms` in this mode. Graph loading and transfer
remain outside the timer. The default `--time-scope compute` preserves older
compute-only measurements.

For separate RAM/backend/answer timings, use
`--time-scope stages --download-output yes` with any supported engine.
It parses the graph once into host COO arrays, rebuilds backend graph
structures on every repetition, and separately times graph build/upload,
transposition, planning, complete RPQ answer construction, host allocation,
answer extraction, pair restoration and cleanup. Disk I/O and parsing are
excluded from the independently measured `total_memory_ms`. The legacy CSV
columns keep their positions; staged columns are appended only in this mode.
Raw per-repetition phase timings are written as `stage_run` lines to stderr.
cuBool build/extraction API timings are **not pure PCIe copy timings**.
See [the staged benchmark guide](docs/benchmark-stages.md) for commands,
column definitions, memory requirements and CPU comparison caveats.

```bash
./build/benchmark/rpq_bench \
  --backend gpu --engine batches --batch-size 128 \
  --graph testdata/graph \
  --queries testdata/cases/any-any/queries.txt \
  --expected testdata/cases/any-any/expected.txt \
  --warmup 0 --repeat 1
```

The default batch size is 128. Larger batches may use more GPU memory. Choosing
by root count is a heuristic: fewer roots need not mean a faster query. All ten
small-graph `any-any` expected cardinalities pass on the CUDA backend.
For detailed batch statistics, add `--profile-batches yes`; it synchronizes
the GPU between phases and therefore changes the measured runtime.

The profiling procedure, first CPU/GPU baseline and Nsight findings are in
[`docs/profiling.md`](docs/profiling.md). `scripts/profile_rpq.sh` captures an
NVTX-annotated Nsight Systems report and handles the split Ubuntu Nsight package
layout used by the development machine.
