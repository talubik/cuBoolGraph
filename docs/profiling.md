# RPQ profiling baseline

This document records the first profiling pass before changing the sparse
matrix backend or the RPQ data representation.

> **Diagnostic correction (2026-11-01):** Earlier `--profile-batches yes`
> measurements in Release builds were not explicitly synchronized at phase
> boundaries: the `cudaDeviceSynchronize()` call was inside `assert`, which
> `-DNDEBUG` removes. The profiler now performs and checks the synchronization
> directly. Treat older batch-phase timings below as approximate attribution,
> not synchronized GPU phase measurements. Corrected profiles of queries 2,
> 6, 8 and 10 are in [`PROGRESS.md`](../PROGRESS.md#four-workload-batch-profile-2026-11-01).

## Environment

- GPU: NVIDIA GeForce GTX 1660 SUPER, 6 GiB, compute capability 7.5
- Driver: 595.84
- cuBool backend: CUDA/nsparse from the pinned submodule
- Nsight Systems: 2023.4.4
- Nsight Compute: 2024.1.1
- Build: `Release`

GPU clocks are not locked and the desktop compositor uses the same GPU. Treat
differences below roughly 10% as noise until benchmarks are repeated with
locked clocks and an idle display session.

## Method

The graph and its transposes are built before query timing. Each ordinary
benchmark has warm-up runs followed by repeated measured runs. Nsight runs use
one measured invocation because tracing changes wall-clock timings.

The RPQ implementation has nested NVTX ranges for:

- the complete `rpq` call;
- each fixed-point iteration;
- each active label;
- automaton `MxM`;
- graph `MxM`;
- the inverted reachable mask;
- reachable-set update and frontier cardinality.

Reproduce a trace with:

```bash
scripts/profile_rpq.sh \
  rpqbench-mm \
  testdata/cases/con-any/queries.txt \
  10 \
  /tmp/rpqbench-con-any-q10
```

## Correctness

All 18 `con-any` and all 18 `any-con` queries on `testdata` match the
cardinalities in their `expected.txt` files. The parser tests and the original
RPQ tests also pass.

## Small graph

`testdata/graph` contains 24,225 vertices and 63,052 labeled edges. For all 18
`con-any` queries, the sequential cuBool backend is much faster than the CUDA
backend. Representative warm medians are:

| Query line | CPU, ms | GPU, ms | CPU advantage |
|---:|---:|---:|---:|
| 1 | 0.011 | 1.305 | 119x |
| 2 | 0.055 | 7.209 | 131x |
| 10 | 0.088 | 19.086 | 217x |
| 14 | 0.183 | 20.427 | 112x |

These runs are dominated by CUDA API, allocation, synchronization and kernel
launch overhead rather than useful GPU work.

## Full RPQBench graph

`rpqbench-mm` contains 4,981,143 vertices and 15,322,619 labeled edges. Results
are workload-dependent:

| Query | Shape | Answers | CPU median, ms | GPU median, ms | Faster backend |
|---:|---|---:|---:|---:|---|
| 2 | fixed concatenation | 1,062 | 13.052 | 7.092 | GPU, 1.84x |
| 10 | transitive closure | 2,106 | 61.906 | 130-156 | CPU, 2.1-2.5x |

The range for query 10 reflects unlocked GPU clocks and desktop activity.

## Nsight findings for full-graph query 10

The query performs 18 fixed-point iterations. It invokes 36 operations of each
kind because two labels are active.

| NVTX operation | Calls | Wall time, ms | GPU kernel time, ms |
|---|---:|---:|---:|
| graph `MxM` | 36 | 113.327 | 104.021 |
| automaton `MxM` | 36 | 27.227 | 9.886 |
| reachable update | 18 | 15.036 | 10.284 |
| inverted mask | 36 | 9.453 | 1.868 |

The entire profiled RPQ call took 165.176 ms and launched 1,871 kernels. The
dominant graph multiplication contains:

- `nsparse::fill_nz_block_row<..., 2048>`: 38.092 ms in one launch;
- segmented radix-sort kernels: approximately 39 ms in 30 launches;
- large-row nonzero counting: approximately 15.8 ms in five launches.

Nsight Compute shows that `fill_nz_block_row<..., 2048>` launches only three
blocks of 256 threads on a 22-SM GPU:

- grid size: 3 blocks;
- waves per SM: 0.03;
- achieved occupancy: 25%;
- SM throughput: 2.58%;
- DRAM throughput: 1.07%;
- duration: approximately 41 ms under metric replay.

The kernel is neither compute-bandwidth nor memory-bandwidth limited. It has
too little grid-level parallelism and a large amount of work concentrated in a
few sparse output rows. Changing only CUDA block size is therefore unlikely to
solve the problem.

## Tested mask transformation

Applying `next_frontier &= !reachable` once after all labels is algebraically
equivalent to applying it after every label. It was tested, but did not produce
a stable speedup and can make the accumulator larger before the next label's
`MxM`. The original per-label mask was retained.

## Tested vertex-major formulation

The equivalent formulation `(A^T F G)^T = G^T F^T A` was prototyped so the
frontier had shape `|V| x |Q|` instead of `|Q| x |V|`. It produced correct
answers for all 36 supported test queries, but full-graph query 10 slowed to
approximately 921 ms. Although it removes the tiny-row grid, the generic
backend then considers millions of possible graph rows. The prototype was
removed; a useful replacement must operate only on active vertices rather than
simply transposing the matrices.

## Recommended next implementation step

The current frontier has only as many rows as the query automaton, while each
row spans millions of graph vertices. The nsparse row-oriented SpGEMM can map a
long active row to only a few blocks. The next prototype should represent the
frontier as one sparse vector per automaton state and expand graph neighbors
with many blocks per active vector. This directly targets the measured
under-parallelization. A smaller preliminary change is to replace the tiny
automaton `MxM` with explicit propagation over automaton transitions, avoiding
the generic SpGEMM setup for a matrix with only a handful of states.

## State-partitioned cuBool prototype

The recommended representation is now available as `--engine vectors`. It uses
one sparse vector per automaton state and only cuBool algebraic operations:
`VxM`, `Vector_EWiseAdd`, and `Vector_EWiseMulInverted`. The last operation was
added to the pinned cuBool dependency as the vector counterpart of its existing
matrix inverted mask; its CUDA implementation uses Thrust `set_difference`.

All 18 `con-any` and all 18 `any-con` small-dataset cardinalities match the
expected results on the CUDA backend. On the full graph, warm three-run medians
from the same session were:

Transitions with the same source or destination are grouped using boolean
distributivity, and the cheaper grouping is selected for each label. The table
combines the original matrix baseline with the final warm 20-run vector
measurements:

| Query | Matrix frontier, ms | State vectors, ms | Speedup |
|---:|---:|---:|---:|
| 2 | 7.071 | 0.772 | 9.16x |
| 10 | 144.648 | 9.149 | 15.81x |

This confirms the profiling hypothesis for the long-running transitive query.
The gain is smaller on short queries because CUDA launch and temporary-storage
overheads account for a larger fraction of their runtime.

The vector engine also tracks which per-state frontiers are empty and excludes
their outgoing automaton transitions before grouping. Since an empty vector
multiplied by any graph matrix remains empty, this does not change semantics.
It improved full-graph query 10 from 38.888 ms to 35.605 ms (about 9%) while
query 2 stayed within run-to-run noise.

The automaton transitions are also compiled once per query into an execution
plan. For every label the plan contains deduplicated source-to-destinations and
destination-to-sources groups, already oriented for a forward or reversed
query. The fixed-point loop therefore no longer reverses endpoints, allocates
temporary grouping vectors, or repeatedly scans the flat transition list.
Plan construction is included in `setup_ms` (about 0.005 ms for queries 2 and
10), outside the measured RPQ call. Twenty-run medians were 4.810 ms for query
2 and 35.809 ms for query 10; the query-10 change is within GPU run-to-run
noise, as expected for its small 12-transition automaton.

## GPU memory reuse

The cuBool device allocator previously mapped every temporary allocation and
deallocation directly to `cudaMalloc` and `cudaFree`. Sparse vector operations
create several temporary Thrust vectors per call, so this introduced implicit
synchronization into the fixed-point loop. `CudaInstance` now keeps a bounded
512 MiB best-fit cache of released device blocks. Cached memory is released on
`cuBool_Finalize`, and the complete cache is dropped and allocation retried if
CUDA reports an out-of-memory condition.

The vector union implementation also no longer creates a worst-case temporary,
allocates a second exact-sized result, and copies into it. It writes directly
into the result allocation and shrinks its logical size after `set_union`.

On full-graph query 10, the memory pool reduced the 20-run median from 35.809
ms to 26.868 ms. Removing the second union buffer reduced it further to 24.574
ms. Finally, the row-count-to-offset scan inside `VxM` was changed to operate
in place, removing one `nnz(frontier) + 1` temporary; query 10 then measured
23.641 ms and query 2 measured 2.707 ms. All 36 supported small-data queries
still match their expected cardinalities.

Finally, the engine tracks whether each accumulated `reachable` vector is
empty. It skips the inverted mask until that state is first reached, counts
`next_frontier` before the reachable update, and skips the union for empty
frontiers. Query 10 decreased from 23.641 ms to 22.072 ms. During the final
query-2 comparison GPU timings were about 14% slower globally; paired medians
were 7.071 ms for the matrix engine and 3.057 ms for vectors, preserving a
2.31x advantage rather than indicating a vector-engine regression.

## Hybrid sparse-output VxM

The original `VxM` always allocated, cleared, reduced, and scanned a dense
marker with one 32-bit entry per graph vertex. On the full graph this is about
19 MiB per call even when the result contains only a few vertices. The CUDA
backend now first computes the number of outgoing edges selected by the sparse
frontier. If that number is at most one quarter of the graph vertex count, it:

1. gathers only the destination indices of selected edges;
2. sorts this candidate array;
3. removes duplicates with `unique`;
4. returns it directly as the sparse result vector.

Larger expansions retain the previous dense-marker implementation. This keeps
the optimization safe for dense frontiers, where sorting a large duplicate
candidate array would be more expensive.

On full-graph query 10 the 20-run median decreased from 22.072 ms to 9.149 ms;
query 2 decreased from 2.707 ms to 0.772 ms. Under Nsight Systems, the 35 `VxM`
calls took 8.325 ms in total, compared with 24.403 ms in the earlier dense
profile. All 36 supported small-data query cardinalities remain correct.

## Full RPQBench query suite after optimization

All 18 `con-any` and all 18 `any-con` queries were run on the full 4,981,143
vertex graph with two warm-ups and ten measured repetitions per engine. The
matrix and vector engines produced identical cardinalities for every query, and
the vector engine was faster on all 36 queries.

| Query set | Minimum | Median | Geometric mean | Maximum | Ratio of median sums |
|---|---:|---:|---:|---:|---:|
| `con-any` | 3.40x | 7.61x | 10.19x | 70.64x | 11.46x |
| `any-con` | 1.17x | 11.10x | 8.95x | 54.92x | 29.55x |
| Combined | 1.17x | 8.74x | 9.55x | 70.64x | 16.92x |

Across all queries, the sum of matrix medians was 1,778.269 ms versus 105.082
ms for state vectors. The smallest gain was `any-con` query 13 (6.325 ms versus
5.425 ms); the largest was `con-any` query 12 (135.353 ms versus 1.916 ms).
Per-query medians, p95 values, cardinalities, and speedups are stored in
[`benchmark/results/rpqbench-full-gpu-2026-09-19.csv`](../benchmark/results/rpqbench-full-gpu-2026-09-19.csv).

## Full suite with GPU input and output preparation

A later run used both query files in one process, so the nine graph matrices
were read and uploaded once. Both engines used two warm-ups and ten measured
runs per query. With `--download-output yes`, each timed run also projected
the accepting states and copied every answer vertex index from GPU to CPU.
The two engines returned the same cardinality on all 36 queries.

| Engine | One-time setup, ms | Query setup sum, ms | Sum of query medians with output, ms | One-pass estimate, ms |
|---|---:|---:|---:|---:|
| matrix | 1,737.912 | 20.935 | 1,548.359 | 3,307.206 |
| vectors | 1,732.263 | 0.149 | 86.039 | 1,818.451 |

The one-pass estimate adds one-time setup and per-query medians; it excludes
warm-ups, extra measured repetitions, result-handle cleanup, and finalization.
It is not a directly timed whole-process run. The one-time setup includes
file parsing and backend initialization as well as GPU upload and graph
transposition, so it does not isolate PCIe transfer time. The query-only ratio
with output transfer is 18.00x; the one-pass estimate ratio is 1.82x because
graph loading dominates. The graph-load component alone was 1,144.193 ms for
matrix and 1,152.786 ms for vectors. Full query CSV files are
[`matrix`](../benchmark/results/rpqbench-full-transfer-matrix-36.csv) and
[`vectors`](../benchmark/results/rpqbench-full-transfer-vectors-36.csv).

A separate whole-process, one-pass measurement (`--warmup 0 --repeat 1`)
included reading the graph, GPU setup and upload, all 36 queries, answer
download, cleanup, and `cuBool_Finalize`. Three independent runs gave
`vectors` 2.61, 1.97, 1.95 s (median 1.97 s) and `matrix` 3.43, 3.45,
3.43 s (median 3.43 s), a 1.74x wall-clock advantage. The first vector run
spent 1.78 s on graph loading versus about 1.16 s in the later runs.

## Full-graph any-any query 8 (reverse batches)

Command:

```bash
./build/benchmark/rpq_bench \
  --graph rpqbench-mm --queries testdata/cases/any-any/queries.txt \
  --backend gpu --engine batches --batch-size 512 \
  --batch-direction reverse --query 8 --warmup 0 --repeat 1 \
  --profile-batches yes
```

This opt-in profile synchronizes the GPU at phase boundaries, so times are
wall-clock phase durations, not raw GPU kernel times. One profiled run took
25.503 s and produced 9,174,069,984 answer pairs. It processed 76,483
candidate roots in 150 batches, with 472 fixed-point iterations in total,
2,037 graph MxM calls and 9,434 scatter unions.

| Phase / label | MxM calls | Time, ms |
|---|---:|---:|
| `partOf` (7), including scatter unions | 330 | 23,990.714 |
| `editor` (5), including scatter unions | 569 | 327.030 |
| `coauthor` (6), including scatter unions | 569 | 254.092 |
| `predecessor` (9), including scatter unions | 569 | 220.181 |
| Frontier mask/reachable update | — | 597.072 |
| Batch matrix initialization | — | 64.833 |
| Batch matrix cleanup | — | 46.763 |

At depth 1 (the second expansion), 9,166,621,586 new state-vertex pairs
appear across all batches, about 99.9% of the 9,174,244,790 total new
state-vertex pairs. The maximum frontier in one batch was 112,515,082.
Thus the dominant cost is materializing and unioning the very large output of
the final reverse `partOf` multiplication, not the number of closure
iterations or first-label candidate discovery. The no-profile run took
26.111 s; these are single runs, not medians.

Nsight Systems captured a CUDA stream for this query, but the installed
importer rejected it with a wrong-event-order error. The phase breakdown
above comes from the built-in synchronized batch profiler.

### Follow-up: separate multiplication and scatter costs

With `--profile-batches yes`, the batch profiler now reports `mxm_ms` and
`scatter_ms` for each label. On query 8 with reverse batches of 512, `partOf`
accounted for 330 MxM calls (16,572.802 ms) and 330 frontier unions
(5,279.384 ms) in one synchronized run. The other labels and frontier update
were much smaller. Profiling synchronizes after each group, so these are
diagnostic phase times, not directly comparable to an unprofiled runtime.

The original nsparse SpGEMM path for large rows sorted generated columns but
left duplicates in its output CSR. A small GPU regression reproduces this:
two input rows with 6,000 generated columns and 1,000 overlaps gave 6,000
stored entries instead of 5,000. The same problem appeared in query 8's
`partOf` product for graph source 3,637,817. With batch size 768 it inflated
the full answer to 9,547,721,764 stored pairs. The large-row path now
compacts sorted columns in parallel, updates CSR row sizes, and copies only
unique columns into the result. Batches of 512 and 768 now both return
9,174,069,984 pairs.

Once SpGEMM produced valid Boolean CSR matrices, unioning active source-state
frontiers *before* multiplying by a shared graph label became valid in the
implementation: `(F1 | F2) * G = (F1 * G) | (F2 * G)`. The batch engine uses
this path only when every source transition for the label has one destination
and at least one destination has multiple incoming states. For query 8,
`partOf` dropped from 330 MxM calls and 330 output unions to 165 MxM calls,
165 input unions, and 165 output unions. Its synchronized phase time fell
from 21.852 s to 9.756 s.

With `--batch-size 512 --batch-direction reverse --time-scope query
--download-output no --warmup 1 --repeat 3`, the query-8 median fell from
23.551 s to 11.897 s (1.98x). Graph loading and downloading all answer pairs
are outside this timer; plan construction, batch execution, final-state union,
and answer cardinality are inside. In one full-graph pass, all ten `any-any`
queries retained their previous cardinalities, while the sum of query times
fell from 32.772 s to 19.673 s. These are timings on the GTX 1660 SUPER,
not portable performance guarantees.

### Query 8: inside the remaining SpGEMM

The optional `NSPARSE_PROFILE_SPGEMM=1` diagnostic synchronizes the GPU at
internal SpGEMM stage boundaries and writes `nsparse_*` records to stderr.
For example, run the command above with `env NSPARSE_PROFILE_SPGEMM=1` before
the executable and redirect stderr to a log. Leave the variable unset for
performance measurements; these synchronized stage durations are diagnostic
wall-clock times, not isolated CUDA kernel times.

On the same full graph, reverse batches of 512, query 8, one profiled run
returned 9,174,069,984 pairs. For its 165 `partOf` multiplications:

| SpGEMM stage | Cumulative time, ms |
|---|---:|
| `count_nz` | 8,129.5 |
| `fill_nz` | 169.0 |
| Reuse of large-row hash table | 307.5 |

Within `count_nz`, the large-row path accounts for 8,101.1 ms. Its 159
invocations process 75,019 large rows and generate 9,983,196,042 candidate
entries. The cumulative large-row time is split into gathering candidates
(3,646.7 ms), segmented radix sorting (3,424.7 ms), deduplication (424.6 ms),
and setup/temporary storage (601.0 ms). Other `count_nz` work is small by
comparison. The synchronized outer batch profiler attributed 8,684.9 ms
to the 165 `partOf` MxM calls and 348.1 ms to their frontier unions.

Across all 165 input matrices, 76,391 rows were nonempty: 67,723 had one
nonzero (88.7%), 7,929 had two (10.4%), and 739 had at least three (1.0%);
the maximum row degree was 47. Thus a promising next experiment is a
single-nonzero-row fast path that copies the corresponding sorted graph row
directly, plus a sorted two-row merge, retaining general SpGEMM for larger
rows. This is a proposed optimization, not a measured speedup.

### Follow-up: single-nonzero-row fast path (2026-10-23)

The per-row-degree profile shows where the output actually comes from. Of the
9,174,069,984 `partOf` product entries in query 8, rows with one input
nonzero produced 7,904,802,367 (86.2%); rows with two produced 1,210,330,476
(13.2%); rows with three or more produced 58,937,141 (0.6%). The one-input
rows generate no duplicates because their output is already one sorted CSR
row from the graph.

An initially opt-in `NSPARSE_SINGLE_ROW_FASTPATH=1` path separates these rows before
general SpGEMM. The remaining rows use the original algorithm; their result
and the direct graph rows are assembled into one CSR result. It applies only
when the accumulated output is empty, the right operand has at least one
million entries, the left has at most 4096 rows, and its average occupancy is
at most two entries per row. The small exact-pair GPU regression covers mixed single/multiple
rows and an all-single-row input.

On the GTX 1660 SUPER, with full `rpqbench-mm`, query 8, reverse batches of
512, `--time-scope query --download-output no --warmup 1 --repeat 3`, the
same-machine medians were 10.770 s without the fast path and 4.552 s with it
(2.37x). Both runs returned 9,174,069,984 pairs. These ordinary timings had
no synchronized profiling enabled. In one pass over all ten full-graph
`any-any` queries with auto direction and batch size 512, every answer
cardinality matched between versions; the sum of per-query times was 18.344 s
without and 11.953 s with the fast path. That sum is from single runs, not a
median or an end-to-end process time.

Those were the initial opt-in measurements. The subsequent conservative
default dispatch and its new A/B comparison are documented below. Graph
load/upload and full pair download remain outside both measurements.

### Validation on a changed graph and default dispatch (2026-10-23)

No independent second large graph is present in this repository. For a
reproducible additional workload, `bash scripts/derive_half_partof_graph.sh`
creates a temporary graph with the same vertices and other labels but every
second `partOf` edge removed. This is a derived graph, **not independent**
evidence across datasets.

```bash
derived_graph=$(bash scripts/derive_half_partof_graph.sh)
make bench-q8 BENCH_GRAPH="$derived_graph"
NSPARSE_SINGLE_ROW_FASTPATH=0 make bench-q8 BENCH_GRAPH="$derived_graph"
```

On this derived graph, query 8 returned 4,786,909,807 pairs in both variants.
With reverse batches of 512, query-scope timing, no pair download, one warmup
and three measured repetitions, the median was 5.964 s for general SpGEMM
and 2.613 s with the initial fast path (2.28x).

The fast path is now enabled by default only for the eligible matrix shapes
described above and when single-entry rows account for at least half of the
left operand's nonzeros. Otherwise it falls back to general SpGEMM. Set
`NSPARSE_SINGLE_ROW_FASTPATH=0` to disable it. A GPU regression also checks
the no-single-row fallback and exact pairs.

On the full graph with the final default dispatch, the query-8 median was
4.721 s versus 10.705 s with the fast path disabled (2.27x); both returned
9,174,069,984 pairs. On the derived graph, the default median was 2.608 s
versus 5.964 s without the path (2.29x). In a single pass over all ten
full-graph `any-any` queries, every answer cardinality matched the disabled
baseline; the sum of per-query times was 12.074 s default versus 18.344 s
disabled. Those sums are not medians or end-to-end process times.

Use `make bench-q8` and `NSPARSE_SINGLE_ROW_FASTPATH=0 make bench-q8` for a
same-machine comparison. `make profile-q8` deliberately disables the fast
path to expose the general SpGEMM stage timings.
