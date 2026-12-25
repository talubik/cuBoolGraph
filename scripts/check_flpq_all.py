#!/usr/bin/env python3
"""Resumable exact-pair GPU validation of all extracted FLPQ_Data Wikidata RPQs.

Each external language is executed as an independent-endpoint any-any query.
Only required stored labels are converted/uploaded. Successful temporary pair
exports are deleted after exact comparison unless --keep-pairs is supplied.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def header(path):
    with path.open() as stream:
        if stream.readline().strip().lower() != "%%matrixmarket matrix coordinate pattern general":
            raise ValueError(f"unsupported matrix: {path}")
        for line in stream:
            if line.strip() and not line.startswith("%"):
                rows, cols, count = map(int, line.split())
                if rows != cols or not 0 < rows < 2**32 or count < 0:
                    raise ValueError(f"invalid dimensions: {path}")
                return rows, count
    raise ValueError(f"missing dimensions: {path}")


def translate(expression):
    tokens = re.findall(r"P[0-9]+(?:_r)?|\$|[()|*+?]", expression)
    if "".join(tokens) != "".join(expression.split()):
        raise ValueError(f"unsupported external regex: {expression}")
    output, labels, previous = [], set(), None
    for token in tokens:
        starts = token.startswith("P") or token in ("(", "$")
        ends = previous is not None and (previous.startswith("P") or previous in (")", "*", "+", "?", "$"))
        if starts and ends:
            output.append("/")
        if token.startswith("P"):
            inverse = token.endswith("_r")
            label = token[:-2] if inverse else token
            labels.add(label)
            output.append(("^" if inverse else "") + f"<{label}>")
        elif token == "$":
            # Empty word as closure of a guaranteed-absent relation. This
            # avoids changing the project parser while preserving semantics.
            output.append("(<__flpq_missing_epsilon__>)*")
        else:
            output.append(token)
        previous = token
    return "".join(output), sorted(labels)


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=Path("build/benchmark/rpq_bench"))
    parser.add_argument("--tool", type=Path, default=Path("build/flpq_matrix_tool"))
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--queries", help="comma-separated external query IDs; default all")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per benchmark process")
    parser.add_argument("--keep-pairs", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    benchmark, tool = args.benchmark.resolve(), args.tool.resolve()
    inventory = sorted(source.glob("queries/rpq/*/*.re"), key=lambda p: int(p.parent.name))
    if not inventory:
        raise ValueError("no extracted external queries")
    selected = set(map(int, args.queries.split(","))) if args.queries else None
    if selected and selected - {int(p.parent.name) for p in inventory}:
        raise ValueError("requested external query is missing")
    configuration = {"source": str(source), "benchmark_sha256": sha256(benchmark),
                     "tool_sha256": sha256(tool), "backend": args.backend,
                     "engine": "batches", "automaton": "min-dfa", "batch_size": 512,
                     "direction": "auto", "warmup": 0, "repeat": 1,
                     "time_scope": "stages", "single_row_fastpath_env": os.getenv("NSPARSE_SINGLE_ROW_FASTPATH", "default"),
                     "queries_available": len(inventory)}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != configuration:
        raise ValueError("existing manifest differs; use a new output directory")
    save(manifest, configuration)
    cache = output / "converted"
    cache.mkdir(exist_ok=True)
    summary = {}
    for path in output.glob("q*/comparison.json"):
        row = json.loads(path.read_text())
        summary[str(row["query"])] = row
    for query_file in inventory:
        query_id = int(query_file.parent.name)
        if selected and query_id not in selected:
            continue
        key = str(query_id)
        reference = query_file.parent / "results.mtx"
        reference_hash = sha256(reference)
        query_hash = sha256(query_file)
        old = summary.get(key)
        if (old and old.get("status") == "passed" and old.get("reference_sha256") == reference_hash
                and old.get("query_sha256") == query_hash):
            print(f"q{query_id}: resume, already exact", flush=True)
            continue
        directory = output / f"q{query_id:03d}"
        directory.mkdir(exist_ok=True)
        row = {"query": query_id, "reference_sha256": reference_hash,
               "query_sha256": query_hash, "status": "running"}
        save(directory / "comparison.json", row)
        started = time.monotonic()
        print(f"q{query_id}: preparing", flush=True)
        try:
            domain, count = header(reference)
            expression, labels = translate(query_file.read_text())
            graph = directory / "graph"
            graph.mkdir(exist_ok=True)
            stored = [label for label in labels if (source / "graph" / f"{label}.mtx").exists()]
            if not stored:
                raise ValueError("no stored labels; graph domain metadata must be prepared explicitly")
            for index, label in enumerate(stored, 1):
                original = source / "graph" / f"{label}.mtx"
                if header(original)[0] != domain:
                    raise ValueError("graph/reference dimensions differ")
                converted = cache / f"{label}.txt"
                if not converted.exists():
                    temporary = converted.with_suffix(f".{time.time_ns()}.partial")
                    subprocess.run([str(tool), "convert", str(original), str(temporary)], check=True)
                    temporary.replace(converted)
                linked = graph / f"{index}.txt"
                if not linked.exists():
                    os.link(converted, linked)
            (graph / "edges.txt").write_text("".join(f"<{label}> {index}\n" for index, label in enumerate(stored, 1)))
            (graph / "vertices.txt").write_text("")
            (directory / "queries.txt").write_text(f"{query_id},?s {expression} ?t\n")
            (directory / "expected.txt").write_text(f"{query_id};{count};0\n")
            pairs_directory = directory / f"pairs-{time.time_ns()}"
            command = [str(benchmark), "--graph", str(graph), "--queries", str(directory / "queries.txt"),
                       "--expected", str(directory / "expected.txt"), "--backend", args.backend,
                       "--engine", "batches", "--automaton", "min-dfa", "--batch-size", "512",
                       "--batch-direction", "auto", "--time-scope", "stages", "--download-output", "yes",
                       "--warmup", "0", "--repeat", "1", "--output-pairs", str(pairs_directory)]
            row.update(domain=domain, expected=count, expression=expression, labels=stored, command=command,
                       attempts=[])
            print(f"q{query_id}: GPU/CPU run, expected={count}", flush=True)
            for direction in ("auto", "forward", "reverse"):
                command[command.index("--batch-direction") + 1] = direction
                row["command"] = list(command)
                with (directory / f"benchmark-{direction}.csv").open("w") as stdout, (directory / f"benchmark-{direction}.log").open("w") as stderr:
                    result = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=args.timeout)
                row["attempts"].append({"direction": direction, "returncode": result.returncode})
                if result.returncode == 0:
                    # Preserve every attempt and keep stable paths for consumers.
                    (directory / "benchmark.csv").write_bytes((directory / f"benchmark-{direction}.csv").read_bytes())
                    (directory / "benchmark.log").write_bytes((directory / f"benchmark-{direction}.log").read_bytes())
                    break
                log = (directory / f"benchmark-{direction}.log").read_text()
                if "cuBool status 1" not in log or direction == "reverse":
                    raise RuntimeError(f"benchmark failed ({direction}): {log[-1000:]}")
                print(f"q{query_id}: cuBool failure ({direction}), trying one orientation", flush=True)
            answer = pairs_directory / "query-1.tsv"
            print(f"q{query_id}: exact comparison", flush=True)
            compared = subprocess.run([str(tool), "compare", str(reference), str(answer)],
                                      capture_output=True, text=True, check=True)
            differences = json.loads(compared.stdout)
            with (directory / "benchmark.csv").open() as stream:
                timing = list(csv.DictReader(stream))
            correct_count = len(timing) == 1 and timing[0]["correct"] == "yes"
            row.update(differences=differences, timing=timing,
                       status="passed" if differences["exact_match"] and correct_count else "mismatch")
            if row["status"] == "passed" and not args.keep_pairs:
                # Only this invocation's explicitly named temporary export.
                answer.unlink()
                pairs_directory.rmdir()
                row["export_retained"] = False
            else:
                row["export_retained"] = str(answer)
        except Exception as error:
            row.update(status="error", error=str(error))
        row["elapsed_seconds"] = time.monotonic() - started
        summary[key] = row
        save(directory / "comparison.json", row)
        statuses = {status: sum(r["status"] == status for r in summary.values())
                    for status in ("passed", "mismatch", "error")}
        save(output / "summary.json", {"configuration": configuration, "statuses": statuses,
                                      "results": sorted(summary.values(), key=lambda r: r["query"])})
        print(f"q{query_id}: {row['status']}; {statuses}", flush=True)
    relevant = [summary.get(str(int(q.parent.name)), {}) for q in inventory
                if selected is None or int(q.parent.name) in selected]
    with (output / "summary.csv").open("w", newline="") as stream:
        fields = ["query", "status", "expected", "actual", "missing", "extra", "duplicates",
                  "compute_ms", "upload_build_ms", "download_ms", "total_memory_ms", "elapsed_seconds"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in sorted(summary.values(), key=lambda row: row["query"]):
            differences = result.get("differences", {})
            timing = result.get("timing", [{}])[0]
            writer.writerow({"query": result["query"], "status": result["status"],
                             "expected": result.get("expected", ""), "actual": differences.get("rows", ""),
                             **{key: differences.get(key, "") for key in ("missing", "extra", "duplicates")},
                             **{key: timing.get(key, "") for key in ("compute_ms", "upload_build_ms",
                                                                       "download_ms", "total_memory_ms")},
                             "elapsed_seconds": result.get("elapsed_seconds", "")})
    if any(row.get("status") != "passed" for row in relevant):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
