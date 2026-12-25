#!/usr/bin/env python3
"""Exact external Wikidata RPQ 7 check, with bounded-memory disk sorting.

Needs GNU sort and the extracted FLPQ_Data P17 and rpq/7 files. No vertex
renumbering: only input MatrixMarket coordinates change from zero to one.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess


def matrix_header(path):
    with path.open() as stream:
        if stream.readline().strip().lower() != "%%matrixmarket matrix coordinate pattern general":
            raise ValueError(f"not a pattern/general matrix: {path}")
        for line in stream:
            if line.strip() and not line.lstrip().startswith("%"):
                height, width, count = map(int, line.split())
                if height != width or not 0 < height <= 2**32 - 1 or count < 0:
                    raise ValueError(f"invalid dimensions: {path}")
                return height, count
    raise ValueError(f"missing matrix dimensions: {path}")


def matrix_pairs(path):
    domain, count = matrix_header(path)
    with path.open() as stream:
        lines = (line for line in stream if line.strip() and not line.lstrip().startswith("%"))
        next(lines)
        actual = 0
        for line in lines:
            source, target = map(int, line.split())
            if not (0 <= source < domain and 0 <= target < domain):
                raise ValueError(f"invalid coordinate: {path}")
            actual += 1
            yield source, target
        if actual != count:
            raise ValueError(f"matrix nnz mismatch: {path}: {actual} != {count}")


def tsv_pairs(path, domain):
    with path.open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader) != ["source", "target"]:
            raise ValueError(f"unexpected TSV header: {path}")
        for row in reader:
            source, target = map(int, row)
            if not (0 <= source < domain and 0 <= target < domain):
                raise ValueError(f"invalid exported coordinate: {path}")
            yield source, target


def sort_pairs(pairs, destination):
    # Fixed-width hex is a lossless pair encoding. Lexicographic sorting is
    # enough; sort's memory is bounded independently of relation cardinality.
    environment = dict(os.environ, LC_ALL="C")
    with destination.open("w") as output:
        process = subprocess.Popen(["sort", "-S", "128M", "--parallel=2", "-T",
                                    str(destination.parent)], stdin=subprocess.PIPE,
                                   stdout=output, text=True, env=environment)
        try:
            for source, target in pairs:
                process.stdin.write(f"{source:08x}{target:08x}\n")
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("external sort failed")
        except BaseException:
            process.kill()
            process.wait()
            raise


def unique_records(path, counts):
    previous = None
    with path.open() as stream:
        for line in stream:
            counts["rows"] += 1
            if line == previous:
                counts["duplicates"] += 1
            else:
                counts["unique"] += 1
                yield line
            previous = line


def compare_sorted(reference, answer):
    stats = [{"rows": 0, "duplicates": 0, "unique": 0} for _ in range(2)]
    expected = unique_records(reference, stats[0])
    actual = unique_records(answer, stats[1])
    left, right = next(expected, None), next(actual, None)
    missing, extra = 0, 0
    examples = {"missing": [], "extra": []}
    while left is not None or right is not None:
        if left is not None and (right is None or left < right):
            missing += 1
            if len(examples["missing"]) < 10:
                examples["missing"].append([int(left[:8], 16), int(left[8:16], 16)])
            left = next(expected, None)
        elif right is not None and (left is None or right < left):
            extra += 1
            if len(examples["extra"]) < 10:
                examples["extra"].append([int(right[:8], 16), int(right[8:16], 16)])
            right = next(actual, None)
        else:
            left, right = next(expected, None), next(actual, None)
    return {"reference": stats[0], "actual": stats[1], "missing": missing, "extra": extra,
            "examples": examples, "exact_match": missing == extra == 0 and
            stats[0]["duplicates"] == stats[1]["duplicates"] == 0}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="must not already exist")
    parser.add_argument("--benchmark", type=Path, default=Path("build/benchmark/rpq_bench"))
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    source, output = args.source.resolve(), args.output.resolve()
    query = source / "queries/rpq/7/7.re"
    reference = source / "queries/rpq/7/results.mtx"
    matrix = source / "graph/P17.mtx"
    if "".join(query.read_text().split()) != "((P17)*P17)":
        raise ValueError("unexpected external RPQ 7 language")
    domain, count = matrix_header(reference)
    graph_domain, edges = matrix_header(matrix)
    if graph_domain != domain:
        raise ValueError("graph and reference domains differ")
    output.mkdir(parents=True, exist_ok=False)
    graph = output / "graph"
    graph.mkdir()
    with (graph / "1.txt").open("w") as stream:
        stream.write(f"%%MatrixMarket matrix coordinate pattern general\n{domain} {domain} {edges}\n")
        for start, end in matrix_pairs(matrix):
            stream.write(f"{start + 1} {end + 1}\n")
    (graph / "edges.txt").write_text("<P17> 1\n")
    (graph / "vertices.txt").write_text("")
    (output / "queries.txt").write_text("144,?s ((<P17>)*/<P17>) ?t\n")
    (output / "expected.txt").write_text(f"7;{count};0\n")
    print("Preparing external reference for exact comparison", flush=True)
    reference_sorted = output / "reference.sorted.hex"
    sort_pairs(matrix_pairs(reference), reference_sorted)
    report = {"source": str(source), "backend": args.backend, "external_query": "rpq/7",
              "local_workload_query": 144, "domain": domain, "graph_edges": edges,
              "expected_pairs": count, "reference_sha256": digest(reference),
              "matrix_sha256": digest(matrix), "checks": []}
    for automaton in ("min-dfa", "nfa"):
        name = f"reverse-{automaton}"
        command = [str(args.benchmark.resolve()), "--graph", str(graph), "--queries", str(output / "queries.txt"),
                   "--expected", str(output / "expected.txt"), "--backend", args.backend,
                   "--engine", "batches", "--automaton", automaton, "--batch-size", "512",
                   "--batch-direction", "reverse", "--time-scope", "stages",
                   "--download-output", "yes", "--warmup", str(args.warmup),
                   "--repeat", str(args.repeat), "--output-pairs", str(output / name)]
        print(f"Running {name}", flush=True)
        with (output / f"{name}.csv").open("w") as stdout, (output / f"{name}.log").open("w") as stderr:
            subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
        answer_sorted = output / f"{name}.sorted.hex"
        print(f"Comparing every pair: {name}", flush=True)
        sort_pairs(tsv_pairs(output / name / "query-1.tsv", domain), answer_sorted)
        comparison = compare_sorted(reference_sorted, answer_sorted)
        with (output / f"{name}.csv").open() as stream:
            timing = list(csv.DictReader(stream))
        if len(timing) != 1 or timing[0]["correct"] != "yes":
            raise ValueError(f"incorrect benchmark cardinality: {timing}")
        comparison.update(automaton=automaton, direction="reverse", command=command, timing=timing[0])
        report["checks"].append(comparison)
        report["passed"] = all(check["exact_match"] for check in report["checks"])
        (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"automaton": automaton, **comparison["actual"],
                          "missing": comparison["missing"], "extra": comparison["extra"],
                          "exact_match": comparison["exact_match"]}), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
