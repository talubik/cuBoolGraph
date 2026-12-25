SHELL := /bin/bash

CMAKE ?= cmake
BUILD_DIR ?= build
BUILD_TYPE ?= Release
JOBS ?= 4
BACKEND ?= gpu
TEST_ARGS ?= --gtest_brief=1
BENCH_WARMUP ?= 1
BENCH_REPEAT ?= 3
BENCH_BATCH_SIZE ?= 512
BENCH_GRAPH ?= rpqbench-mm

TEST_BIN := $(BUILD_DIR)/tests/cuboolgraph_tests
BENCH_BIN := $(BUILD_DIR)/benchmark/rpq_bench

.PHONY: help configure build test smoke check test-mdb-harness bench-q8 profile-q8

help:
	@echo 'make configure       Configure Release build with tests and benchmark'
	@echo 'make build           Build the project (JOBS=4 by default)'
	@echo 'make test            Run GoogleTest binary (TEST_ARGS=... to filter)'
	@echo 'make smoke           Check all small RPQ queries against expected counts'
	@echo 'make check           Run test and smoke'
	@echo 'make test-mdb-harness Check the MDB wrapper without a database'
	@echo 'make bench-q8        Time full-graph any-any query 8 (not part of check)'
	@echo 'make profile-q8      Profile the general (fast path disabled) SpGEMM'
	@echo 'Overrides: BUILD_DIR, BUILD_TYPE, JOBS, BACKEND, BENCH_*'

configure:
	$(CMAKE) -S . -B "$(BUILD_DIR)" \
		-DCMAKE_BUILD_TYPE="$(BUILD_TYPE)" \
		-DCUBOOL_GRAPH_ENABLE_TESTING=ON \
		-DCUBOOL_GRAPH_ENABLE_BENCHMARK=ON

build: configure
	$(CMAKE) --build "$(BUILD_DIR)" --parallel "$(JOBS)"

test: build
	"$(TEST_BIN)" $(TEST_ARGS)

smoke: build
	bash scripts/check_benchmark.sh "$(BENCH_BIN)" "$(BACKEND)"
	python3 scripts/check_benchmark_stages.py "$(BENCH_BIN)" "$(BACKEND)"

test-mdb-harness:
	python3 -B scripts/check_mdb_bench.py

check: test smoke test-mdb-harness

bench-q8: build
	"$(BENCH_BIN)" --graph "$(BENCH_GRAPH)" \
		--queries testdata/cases/any-any/queries.txt \
		--backend "$(BACKEND)" --engine batches \
		--batch-size "$(BENCH_BATCH_SIZE)" --batch-direction reverse \
		--query 8 --time-scope query --download-output no \
		--warmup "$(BENCH_WARMUP)" --repeat "$(BENCH_REPEAT)"

profile-q8: build
	env NSPARSE_SINGLE_ROW_FASTPATH=0 NSPARSE_PROFILE_SPGEMM=1 "$(BENCH_BIN)" --graph "$(BENCH_GRAPH)" \
		--queries testdata/cases/any-any/queries.txt \
		--backend gpu --engine batches \
		--batch-size "$(BENCH_BATCH_SIZE)" --batch-direction reverse \
		--query 8 --time-scope query --download-output no \
		--warmup 0 --repeat 1 --profile-batches yes
