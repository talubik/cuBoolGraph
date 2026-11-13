#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 4 || $# -gt 6 ]]; then
    echo "Usage: $0 GRAPH_DIR QUERIES_FILE QUERY_LINE OUTPUT_BASENAME [EXPECTED_FILE] [ENGINE]" >&2
    exit 2
fi

graph_dir=$1
queries_file=$2
query_line=$3
output_basename=$4
expected_file=
engine=matrix
if [[ $# -ge 5 ]]; then
    if [[ $5 == "matrix" || $5 == "vectors" ]]; then
        engine=$5
    else
        expected_file=$5
    fi
fi
if [[ $# -eq 6 ]]; then
    engine=$6
fi

benchmark_args=(
    --backend gpu
    --engine "$engine"
    --graph "$graph_dir"
    --queries "$queries_file"
    --query "$query_line"
    --warmup 0
    --repeat 1
)

if [[ -n "$expected_file" ]]; then
    benchmark_args+=(--expected "$expected_file")
fi

nsys profile \
    --trace=cuda,nvtx \
    --sample=none \
    --output="$output_basename" \
    --force-overwrite=true \
    ./build/benchmark/rpq_bench "${benchmark_args[@]}"

report="${output_basename}.nsys-rep"
stream="${output_basename}.qdstrm"
importer=/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter

# Some Ubuntu packages install the target CLI and host importer separately, so
# nsys cannot finalize the qdstrm automatically.
if [[ ! -f "$report" && -f "$stream" && -x "$importer" ]]; then
    LD_LIBRARY_PATH=/usr/lib/nsight-systems/host-linux-x64 \
        "$importer" -i "$stream" -o "$report" -f
fi

if [[ ! -f "$report" ]]; then
    echo "Nsight report was not generated: $report" >&2
    exit 1
fi

nsys stats \
    --report nvtx_sum,cuda_api_sum,cuda_gpu_kern_sum \
    "$report"
