#!/usr/bin/env python3
"""Small staged-timing integration checks (stdlib only; no large datasets)."""

import csv
import io
import math
from pathlib import Path
import subprocess
import sys
import tempfile


MASK = (1 << 64) - 1


def checksum(pairs):
    result = 0
    for source, target in pairs:
        value = (((source << 32) | target) + 0x9E3779B97F4A7C15) & MASK
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
        result = (result + (value ^ (value >> 31))) & MASK
    return result


def main():
    binary = str(Path(sys.argv[1]).resolve())
    backend = sys.argv[2]
    identity = {(i, i) for i in range(5)}
    a = {(0, 1), (1, 2)}
    closure = a | {(0, 2)}
    c_closure = {(1, 1), (1, 3), (1, 4), (3, 1), (3, 3), (3, 4)}
    cycle_diagonal = {(1, 1), (3, 3)}
    cases = [
        ("<V0> <a> ?t", {(0, 1)}),
        ("?s <a> <V2>", {(1, 2)}),
        ("?s (<a>)* ?t", identity | closure),
        ("<V0> <a>/<a> <V2>", {(0, 2)}),
        ("?s ^<a> ?t", {(1, 0), (2, 1)}),
        ("?s (<missing>)* ?t", identity),
        ("<absent> <a> ?t", set()),
        ("?s (<a>|<a>/<a>|<b>) ?t", closure),
        ("<V2> <a> <V0>", set()),
        ("?s ^<missing> ?t", set()),
        ("?s (<a>)? ?t", identity | a),
        ("<V4> (<missing>)* <V4>", {(4, 4)}),
        ("?s ^<a> <V0>", {(1, 0)}),
        ("<V2> ^<a> ?t", {(2, 1)}),
        ("<V2> ^<a>/^<a> <V0>", {(2, 0)}),
        ("?x (<a>)+ ?x", set()),
        ("?x (<c>)+ ?x", cycle_diagonal),
        ("?x (<c>)* ?x", identity),
        ("?x ^<c>/^<c> ?x", cycle_diagonal),
        ("?x (<c>/<c>|<c>/<c>/<c>/<c>) ?x", cycle_diagonal),
        ("?x (<missing>)* ?x", identity),
        ("?x <missing> ?x", set()),
        ("?x (<a>)? ?x", identity),
        ("?s (<c>)+ ?t", c_closure),
    ]
    phase_names = ["upload_build_ms", "graph_prepare_ms", "plan_ms", "compute_ms",
                   "host_output_alloc_ms", "download_ms", "output_map_ms", "cleanup_ms"]
    with tempfile.TemporaryDirectory(prefix="rpq-stages-") as temp:
        graph = Path(temp)
        (graph / "vertices.txt").write_text("".join(f"<V{i}> {i+1}\n" for i in range(5)))
        (graph / "edges.txt").write_text("<a> 1\n<b> 2\n<c> 3\n")
        (graph / "1.txt").write_text("%%MatrixMarket matrix coordinate pattern general\n5 5 2\n1 2\n2 3\n")
        (graph / "2.txt").write_text("%%MatrixMarket matrix coordinate pattern general\n5 5 1\n1 3\n")
        (graph / "3.txt").write_text("%%MatrixMarket matrix coordinate pattern general\n5 5 3\n2 4\n4 2\n4 5\n")
        queries = graph / "queries.txt"
        expected = graph / "expected.txt"
        queries.write_text("".join(f"{i},{q}\n" for i, (q, _) in enumerate(cases, 1)))
        expected.write_text("".join(f"{i};{len(pairs)};0\n" for i, (_, pairs) in enumerate(cases, 1)))
        common = [binary, "--backend", backend, "--graph", str(graph), "--queries", str(queries),
                  "--expected", str(expected), "--time-scope", "stages", "--download-output", "yes",
                  "--batch-size", "2", "--warmup", "1", "--repeat", "3"]
        checks = 0

        def verify(extra, selected, overrides=None):
            nonlocal checks
            output = graph / f"pairs-{checks}"
            command = common + extra + ["--output-pairs", str(output)]
            proc = subprocess.run(command, capture_output=True, text=True, check=True)
            rows = list(csv.DictReader(io.StringIO(proc.stdout)))
            assert [int(r["query_line"]) for r in rows] == selected, proc.stdout
            raw = [dict(token.split("=", 1) for token in line.split()[1:])
                   for line in proc.stderr.splitlines() if line.startswith("stage_run ")]
            assert len(raw) == 3 * len(selected), proc.stderr
            for row in rows:
                line = int(row["query_line"])
                pairs = (overrides or {}).get(line, cases[line-1][1])
                with (output / f"query-{line}.tsv").open() as pair_file:
                    exported = list(csv.DictReader(pair_file, delimiter="\t"))
                actual_pairs = [(int(p["source"]), int(p["target"])) for p in exported]
                assert len(actual_pairs) == len(set(actual_pairs)), actual_pairs
                assert set(actual_pairs) == pairs, (line, actual_pairs, pairs)
                assert not (output / f"query-{line}.tsv.tmp").exists()
                assert row["correct"] == "yes" and int(row["actual"]) == len(pairs), row
                assert int(row["answer_checksum"]) == checksum(pairs), row
                assert row["median_ms"] == row["compute_ms"], row
                assert float(row["p95_ms"]) >= float(row["median_ms"]), row
                for name in phase_names + ["read_parse_ms", "total_memory_ms"]:
                    assert math.isfinite(float(row[name])) and float(row[name]) >= 0, row
                samples = [r for r in raw if int(r["query"]) == line]
                for sample in samples:
                    assert int(sample["actual"]) == len(pairs), sample
                    assert int(sample["answer_checksum"]) == checksum(pairs), sample
                    # Raw phase sums must fit the independently measured total;
                    # allow CSV/log rounding (three decimals per phase).
                    assert sum(float(sample[n]) for n in phase_names) <= float(sample["total_memory_ms"]) + 0.02, sample
                if not pairs:
                    assert int(row["download_payload_bytes"]) == 0, row
                if line in (6, 7, 10, 12):
                    assert int(row["input_payload_bytes"]) == 0 and int(row["download_payload_bytes"]) == 0, row
                checks += 1
            # Refuse to overwrite an existing export, preserving its contents.
            before = (output / f"query-{selected[0]}.tsv").read_bytes()
            collision = subprocess.run(command, capture_output=True, text=True)
            assert collision.returncode != 0 and "already exists" in collision.stderr, collision.stderr
            assert (output / f"query-{selected[0]}.tsv").read_bytes() == before

        verify(["--engine", "auto"], list(range(1, len(cases)+1)))
        verify(["--engine", "auto", "--automaton", "min-dfa"], list(range(1, len(cases)+1)))
        for line in (1, 2, 4, 9):
            verify(["--engine", "matrix", "--query", str(line)], [line])
        for direction in ("forward", "reverse"):
            for line in (3, 5, 8, 11, 16, 17, 18, 19, 20, 21, 22, 23, 24):
                verify(["--engine", "batches", "--batch-direction", direction, "--query", str(line)], [line])
        # A non-diagonal relation must still be available as an explicit
        # compatibility mode, and exporting it must not discard off-diagonals.
        independent_expected = graph / "independent-expected.txt"
        independent_expected.write_text("".join(
            f"{i};{len(c_closure) if i == 17 else len(pairs)};0\n"
            for i, (_, pairs) in enumerate(cases, 1)))
        verify(["--engine", "batches", "--query", "17", "--batch-direction", "reverse",
                "--endpoint-semantics", "independent", "--expected", str(independent_expected)],
               [17], {17: c_closure})
        # Verify the diagonal also in ordinary count-only/query timers, not
        # merely via staged output mapping. Batch size 1 checks row/root maps.
        for scope in ("compute", "query"):
            for direction in ("forward", "reverse"):
                for line in (16, 17, 18, 19, 20, 21, 22, 23):
                    command = common + ["--engine", "batches", "--time-scope", scope,
                        "--download-output", "no", "--batch-direction", direction,
                        "--batch-size", "1", "--query", str(line)]
                    proc = subprocess.run(command, capture_output=True, text=True, check=True)
                    row, = csv.DictReader(io.StringIO(proc.stdout))
                    assert row['correct'] == 'yes' and int(row['actual']) == len(cases[line-1][1]), row
                    assert 'endpoint_semantics=sparql' in proc.stderr, proc.stderr
        for invalid in (["--engine", "auto", "--download-output", "no"],
                        ["--engine", "auto", "--time-scope", "compute", "--output-pairs", str(graph / "invalid")],
                        ["--engine", "auto", "--profile-batches", "yes"],
                        ["--engine", "auto", "--endpoint-semantics", "invalid"]):
            proc = subprocess.run(common + invalid, capture_output=True, text=True)
            assert proc.returncode != 0, proc.stdout
        print(f"Staged benchmark checks passed: {checks} rows / {backend}, three repetitions each; 32 same-vertex count-only cases")


if __name__ == "__main__":
    main()
