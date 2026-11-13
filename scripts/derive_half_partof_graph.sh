#!/usr/bin/env bash

set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [SOURCE_GRAPH_DIR]" >&2
    exit 2
fi

source_graph=$(realpath -e "${1:-rpqbench-mm}")
destination=$(mktemp -d /tmp/cuboolgraph-half-partof-XXXXXX)

for name in edges.txt vertices.txt {1..9}.txt; do
    if [[ "$name" != 7.txt ]]; then
        ln -s "$source_graph/$name" "$destination/$name"
    fi
done

awk '
    NR <= 2 { print; next }
    NR == 3 {
        original = $3
        print $1, $2, int((original + 1) / 2)
        next
    }
    (NR - 4) % 2 == 0 { print }
    END {
        if (NR - 3 != original) {
            print "Unexpected partOf edge count" > "/dev/stderr"
            exit 1
        }
    }
' "$source_graph/7.txt" > "$destination/7.txt"

printf '%s\n' "$destination"
