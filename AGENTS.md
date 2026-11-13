# Working in cuBoolGraph

This project implements regular path queries (RPQ) with Boolean linear algebra
on top of cuBool. Keep algorithmic changes semantically correct for
non-deterministic automata and preserve the answer as source/destination pairs
where the query requires pairs.

## Project map

- `src/regular_path_query.cpp`: RPQ execution, including state-frontier batches.
- `src/rpq_parser.cpp`: RPQBench query parser and automaton construction.
- `benchmark/rpq_bench.cpp`: GPU/CPU runner, answer cardinalities and timing.
- `deps/cuBool/`: submodule containing CUDA/cuBool primitives and nsparse SpGEMM.
- `testdata/`: small graph and expected query cardinalities.
- `rpqbench-mm/`: large graph; do not include it in routine checks.
- `docs/profiling.md`: measurement setup, previous results and caveats.

## Verify changes

Run `make check` for the GoogleTest binary and all small RPQBench cases. Use
`make test TEST_ARGS='--gtest_filter=Suite.Name'` for a focused test. `ctest`
is not configured by this project; a successful `ctest` with zero tests does
not verify anything. `make bench-q8` and `make profile-q8` are explicit,
full-graph GPU tasks and are not part of `make check`.

The smoke check must require every expected query and `correct=yes`; the
benchmark executable's exit status alone does not indicate a cardinality
mismatch. Recheck exact pairs in a targeted test when changing pair mapping,
orientation, masks, or union logic: equal cardinalities are not proof of equal
relations.
cuBool can fall back to CPU when CUDA is unavailable. GPU-specific GoogleTest
cases must check `cuBool_DeviceCaps::cudaSupported`; inspect skipped-test counts
and do not report a skipped case as GPU validation. The benchmark rejects
`--backend gpu` if the selected cuBool backend is CPU.

## Benchmark discipline

For comparable query-8 numbers use reverse batches of 512 on `rpqbench-mm`,
`--time-scope query --download-output no`, and report warmup/repetition count,
GPU model and whether profiling was enabled. This timer includes query setup,
batches, final-state union and cardinality, but excludes graph load/upload and
full pair extraction to CPU. `NSPARSE_PROFILE_SPGEMM=1` and
`--profile-batches yes` synchronize extra phases and are diagnostic only.
Do not compare their wall times directly to ordinary benchmark medians.
The single-row SpGEMM fast path is enabled by default for eligible shapes;
`NSPARSE_SINGLE_ROW_FASTPATH=0` disables it for an A/B comparison. Always
state whether it was enabled when reporting performance. `make profile-q8`
disables it to profile the general SpGEMM stages.

## Change hygiene

The worktree and `deps/cuBool` may contain ongoing user work. Inspect status
and diffs before editing; do not discard unrelated changes or reset the
submodule. Update `PROGRESS.md` with verified outcomes, remaining work and the
exact command for important measurements. Do not claim a speedup without a
same-machine, same-query baseline and correctness check.
