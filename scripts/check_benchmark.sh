#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 BENCHMARK_BINARY gpu|cpu" >&2
    exit 2
fi

benchmark=$1
backend=$2
if [[ ! -x "$benchmark" ]]; then
    echo "Benchmark binary is missing or not executable: $benchmark" >&2
    exit 2
fi
if [[ "$backend" != gpu && "$backend" != cpu ]]; then
    echo "Backend must be gpu or cpu, got: $backend" >&2
    exit 2
fi

for case_name in con-any any-con any-any; do
    case_dir="testdata/cases/$case_name"
    expected_rows=$(awk 'END { print NR }' "$case_dir/queries.txt")
    if [[ "$case_name" == any-any ]]; then
        engines=(batches)
    else
        engines=(matrix vectors)
    fi

    for engine in "${engines[@]}"; do
        echo "Checking $case_name / $engine / $backend" >&2
        args=(
            --graph testdata/graph
            --queries "$case_dir/queries.txt"
            --expected "$case_dir/expected.txt"
            --backend "$backend"
            --engine "$engine"
            --warmup 0
            --repeat 1
            --download-output no
        )
        if [[ "$engine" == batches ]]; then
            args+=(--batch-size 128 --time-scope query)
        fi

        output=$("$benchmark" "${args[@]}")
        printf '%s\n' "$output"
        printf '%s\n' "$output" | awk -F, -v expected_rows="$expected_rows" \
            -v case_name="$case_name" -v engine="$engine" '
            NR == 1 {
                if ($1 != "query_line" || $11 != "correct") {
                    print "Unexpected benchmark CSV header" > "/dev/stderr"
                    failed = 1
                }
                next
            }
            {
                rows++
                if ($11 != "yes" || $9 != $10) {
                    print "Incorrect result: " case_name "/" engine ", query " $1 \
                          ", actual=" $9 ", expected=" $10 > "/dev/stderr"
                    failed = 1
                }
            }
            END {
                if (rows != expected_rows) {
                    print "Missing queries: " case_name "/" engine \
                          ", got=" rows ", expected=" expected_rows > "/dev/stderr"
                    failed = 1
                }
                exit failed
            }'
    done
done
