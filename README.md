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

The benchmark runner parses the RPQBench query syntax (`/`, `|`, `*`, `+` and
parentheses), builds an epsilon-free NFA and checks result cardinalities when an
`expected.txt` file is supplied.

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
currently discarded. The `total_setup_ms` field on stderr separately includes
file reading, graph construction and GPU upload, transposition, and backend
initialization. The graph is loaded once per benchmark process, not once per
query.

The `matrix` and `vectors` engines benchmark `con-any` and `any-con`.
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
compute-only measurements. `con-con` remains unsupported.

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
