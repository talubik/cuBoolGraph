#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 BENCHMARK_BINARY gpu|cpu [nfa|min-dfa]" >&2
    exit 2
fi

benchmark=$1
backend=$2
automaton=${3:-nfa}
if [[ "$automaton" != nfa && "$automaton" != min-dfa ]]; then
    echo "Automaton must be nfa or min-dfa" >&2
    exit 2
fi
if [[ ! -x "$benchmark" ]]; then
    echo "Benchmark binary is missing or not executable: $benchmark" >&2
    exit 2
fi
if [[ "$backend" != gpu && "$backend" != cpu ]]; then
    echo "Backend must be gpu or cpu, got: $backend" >&2
    exit 2
fi

# Keep the complete label mapping but expose only the matrix used by this query.
# The benchmark must not try to load matrices for labels absent from the selected
# workload.
selective_graph=$(mktemp -d)
trap 'rm -rf "$selective_graph"' EXIT
cp testdata/graph/edges.txt testdata/graph/vertices.txt "$selective_graph/"
ln -s "$(realpath testdata/graph/3.txt)" "$selective_graph/3.txt"
printf '1,<Article1> <references> ?obj\n2,<Article1> <creator> ?obj\n' \
    > "$selective_graph/queries.txt"
echo "Checking selective graph-label loading / vectors / $backend" >&2
"$benchmark" \
    --graph "$selective_graph" \
    --queries "$selective_graph/queries.txt" \
    --query 1 \
    --backend "$backend" \
    --engine vectors \
    --automaton "$automaton" \
    --warmup 0 \
    --repeat 1 \
    --download-output no >/dev/null

# With both matrices available, the two-query run must still load one label at
# a time rather than their workload-wide union.
ln -s "$(realpath testdata/graph/2.txt)" "$selective_graph/2.txt"
per_query_log=$(mktemp)
"$benchmark" \
    --graph "$selective_graph" \
    --queries "$selective_graph/queries.txt" \
    --backend "$backend" \
    --engine vectors \
    --automaton "$automaton" \
    --warmup 0 \
    --repeat 1 \
    --download-output no >/dev/null 2>"$per_query_log"
per_query_rows=$(awk '/^query_graph / && / labels=1 / { rows++ } END { print rows + 0 }' \
    "$per_query_log")
rm -f "$per_query_log"
if [[ "$per_query_rows" -ne 2 ]]; then
    echo "Per-query loading regression: expected two single-label loads" >&2
    exit 1
fi

for case_name in con-any any-con any-any con-con mixed missing-vertex missing-label; do
    case_dir="testdata/cases/$case_name"
    expected_rows=$(awk 'END { print NR }' "$case_dir/queries.txt")
    if [[ "$case_name" == any-any ]]; then
        engines=(batches)
    elif [[ "$case_name" == con-con ]]; then
        engines=(vectors)
    elif [[ "$case_name" == mixed || "$case_name" == missing-vertex || "$case_name" == missing-label ]]; then
        engines=(auto)
    else
        if [[ "$automaton" == min-dfa ]]; then
            engines=(vectors)
        else
            engines=(matrix vectors)
        fi
    fi

    for engine in "${engines[@]}"; do
        echo "Checking $case_name / $engine / $backend" >&2
        args=(
            --graph testdata/graph
            --queries "$case_dir/queries.txt"
            --expected "$case_dir/expected.txt"
            --backend "$backend"
            --engine "$engine"
            --automaton "$automaton"
            --warmup 0
            --repeat 1
            --download-output no
        )
        if [[ "$engine" == batches ]]; then
            args+=(--batch-size 128 --time-scope query)
        elif [[ "$engine" == auto ]]; then
            args+=(--batch-size 128 --time-scope compute)
        fi

        if [[ "$case_name" == missing-vertex ]]; then
            missing_vertex_log=$(mktemp)
            output=$("$benchmark" "${args[@]}" 2>"$missing_vertex_log")
            if grep -q '^query_graph ' "$missing_vertex_log"; then
                echo "Missing-vertex regression loaded graph matrices" >&2
                rm -f "$missing_vertex_log"
                exit 1
            fi
            rm -f "$missing_vertex_log"
        else
            output=$("$benchmark" "${args[@]}")
        fi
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
