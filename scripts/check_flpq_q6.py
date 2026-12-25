#!/usr/bin/env python3
"""Verify Wikidata RPQ 6 against the external FLPQ_Data relation (stdlib only).

This particular workload has no P1647 edges, so its reference equals P767.
It is a real external-pair check, but not a nontrivial closure test.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess


def read_matrix(path):
    with path.open() as stream:
        if stream.readline().strip().lower() != "%%matrixmarket matrix coordinate pattern general":
            raise ValueError(f"not a pattern/general MatrixMarket file: {path}")
        lines = (line for line in stream if line.strip() and not line.lstrip().startswith("%"))
        height, width, count = map(int, next(lines).split())
        pairs = []
        for line in lines:
            source, target = map(int, line.split())
            if not (0 <= source < height and 0 <= target < width):
                raise ValueError(f"invalid zero-based coordinate in {path}")
            pairs.append((source, target))
    if height != width or len(pairs) != count or len(set(pairs)) != count:
        raise ValueError(f"inconsistent dimensions/count or duplicates: {path}")
    return height, set(pairs)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="extracted FLPQ_Data wikidata directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory for inputs/logs/answers")
    parser.add_argument("--benchmark", type=Path, default=Path("build/benchmark/rpq_bench"))
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()
    source = args.source.resolve()
    benchmark = args.benchmark.resolve()
    query = source / "queries/rpq/6/6.re"
    reference = source / "queries/rpq/6/results.mtx"
    matrix = source / "graph/P767.mtx"
    if "".join(query.read_text().split()) != "((P1647)*P767)":
        raise ValueError("unexpected external RPQ 6 language")
    if (source / "graph/P1647.mtx").exists():
        raise ValueError("this reduced fixture assumes absent P1647; found a stored matrix")
    domain, expected = read_matrix(reference)
    graph_domain, edges = read_matrix(matrix)
    if domain != graph_domain or expected != edges:
        raise ValueError("the external reference does not equal P767; cannot use reduced fixture")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    graph = output / "graph"
    graph.mkdir()
    # Keep every original vertex index, including isolated vertices. Only
    # MatrixMarket's coordinate base changes to match this project's loader.
    with (graph / "1.txt").open("w") as stream:
        stream.write(f"%%MatrixMarket matrix coordinate pattern general\n{domain} {domain} {len(edges)}\n")
        for start, end in sorted(edges):
            stream.write(f"{start + 1} {end + 1}\n")
    (graph / "edges.txt").write_text("<P767> 1\n")
    # Any-any needs no named endpoints; the matrix header owns the domain.
    (graph / "vertices.txt").write_text("")
    queries = output / "queries.txt"
    queries.write_text("143,?s ((<P1647>)*/<P767>) ?t\n")
    counts = output / "expected.txt"
    counts.write_text(f"6;{len(expected)};0\n")
    report = {
        "source": str(source), "backend": args.backend, "external_query": "rpq/6",
        "local_workload_query": 143, "domain": domain, "expected_pairs": len(expected),
        "reference_sha256": digest(reference), "matrix_sha256": digest(matrix),
        "coordinate_conversion": "matrix coordinates +1 for loader; no vertex renumbering",
        "limitation": "P1647 is absent; this query does not test nontrivial closure",
        "checks": [],
    }
    for direction, automaton in (("forward", "nfa"), ("reverse", "min-dfa")):
        name = f"{direction}-{automaton}"
        command = [str(benchmark), "--graph", str(graph), "--queries", str(queries),
                   "--expected", str(counts), "--backend", args.backend, "--engine", "batches",
                   "--automaton", automaton, "--batch-size", "512", "--batch-direction", direction,
                   "--time-scope", "stages", "--download-output", "yes", "--warmup", "1",
                   "--repeat", "3", "--output-pairs", str(output / name)]
        with (output / f"{name}.csv").open("w") as stdout, (output / f"{name}.log").open("w") as stderr:
            subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
        with (output / name / "query-1.tsv").open() as stream:
            actual_rows = [(int(row["source"]), int(row["target"]))
                           for row in csv.DictReader(stream, delimiter="\t")]
        actual = set(actual_rows)
        with (output / f"{name}.csv").open() as stream:
            timing = list(csv.DictReader(stream))
        if len(timing) != 1 or timing[0]["correct"] != "yes":
            raise ValueError(f"unexpected benchmark result: {timing}")
        check = {"direction": direction, "automaton": automaton, "command": command,
                 "rows": len(actual_rows), "unique_pairs": len(actual),
                 "duplicates": len(actual_rows) - len(actual),
                 "missing": len(expected - actual), "extra": len(actual - expected),
                 "exact_match": actual == expected and len(actual_rows) == len(actual),
                 "missing_examples": sorted(expected - actual)[:10],
                 "extra_examples": sorted(actual - expected)[:10], "timing": timing[0]}
        report["checks"].append(check)
    report["passed"] = all(check["exact_match"] for check in report["checks"])
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
