#!/usr/bin/env python3
"""Local harness regression tests; no MDB installation or graph required."""

import contextlib
import csv
import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.machinery.SourceFileLoader("mdb_bench", str(ROOT / "bench_new"))
spec = importlib.util.spec_from_loader(loader.name, loader)
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench
loader.exec_module(bench)


class HarnessTests(unittest.TestCase):
    def test_recovery_failure_and_opt_out_stop_and_preserve_summary(self):
        for recover in (False, True):
            with self.subTest(recover=recover), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / 'mdb-server').touch()
                (path / 'query').touch()
                queries = path / 'input.txt'
                queries.write_text('120,?s <P1> ?o\n121,?s <P2> ?o\n')
                output = path / 'out'
                old, new = MagicMock(), MagicMock()
                old.poll.return_value = new.poll.return_value = None

                def client(command, **kwargs):
                    old.poll.return_value = -6
                    return subprocess.CompletedProcess(command, 1, stdout=b'', stderr=b'crashed')

                args = [str(path), str(path), str(queries), '--client', str(path / 'query'),
                        '--results', str(output), '--count', '1', '--warmup', '0']
                if not recover:
                    args += ['--no-restart-on-crash']
                with patch.object(bench.socket, 'socket') as sock, \
                        patch.object(bench.subprocess, 'Popen', side_effect=[old, new]) as spawn, \
                        patch.object(bench, 'wait_server', side_effect=[None, RuntimeError('startup failed')]), \
                        patch.object(bench.subprocess, 'run', side_effect=client) as request, \
                        contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                    sock.return_value.__enter__.return_value.connect_ex.return_value = 111
                    bench.main(args)
                self.assertEqual(spawn.call_count, 2 if recover else 1)
                self.assertEqual(request.call_count, 1)
                if recover:
                    new.terminate.assert_called_once()
                with (output / 'runs.csv').open() as stream:
                    row, = csv.DictReader(stream)
                self.assertEqual(row['status'], 'server_crash')
                self.assertTrue((output / 'results.csv').is_file())

    def test_recovery_continues_after_crash_or_client_deadline(self):
        for failure in ('exited', 'assertion', 'deadline'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / 'mdb-server').touch()
                (path / 'query').touch()
                queries = path / 'input.txt'
                queries.write_text('120,?s <P1> ?o\n121,?s <P2> ?o\n')
                output = path / 'out'
                servers = [MagicMock(), MagicMock()]
                for server in servers:
                    server.poll.return_value = None
                attempts = []

                def client(command, **kwargs):
                    attempts.append(Path(command[-1]).name)
                    if len(attempts) == 1:
                        if failure == 'deadline':
                            raise subprocess.TimeoutExpired(command, 11, output=b'')
                        if failure == 'exited':
                            servers[0].poll.return_value = -6
                        else:
                            with (output / 'mdb_paths.log').open('a') as log:
                                log.write("mdb: Assertion `new_info.logical_size >= new_info.real_size' failed.\n")
                        return subprocess.CompletedProcess(command, 1, stdout=b'', stderr=b'connection lost')
                    with (output / 'mdb_paths.log').open('a') as log:
                        log.write('Optimizer duration: 1 ms\nExecution duration: 2 ms\n')
                    return subprocess.CompletedProcess(command, 0, stdout=b'c\n6\n', stderr=b'')

                args = [str(path), str(path), str(queries), '--client', str(path / 'query'),
                        '--results', str(output), '--count', '2', '--warmup', '0']
                with patch.object(bench.socket, 'socket') as sock, \
                        patch.object(bench.subprocess, 'Popen', side_effect=servers) as spawn, \
                        patch.object(bench, 'wait_server'), \
                        patch.object(bench.subprocess, 'run', side_effect=client), \
                        contextlib.redirect_stdout(io.StringIO()):
                    sock.return_value.__enter__.return_value.connect_ex.return_value = 111
                    self.assertEqual(bench.main(args), 1)  # Partial run must not become success.
                    self.assertEqual(spawn.call_count, 2)
                    servers[0].wait.assert_called()
                    servers[1].terminate.assert_called_once()
                self.assertEqual(attempts, ['query-120.rq', 'query-121.rq'] * 2)
                with (output / 'runs.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(rows[0]['status'], 'client_timeout' if failure == 'deadline' else 'server_crash')
                self.assertEqual(rows[0]['actual'], '')
                self.assertEqual(rows[0]['execution_ms'], '')
                self.assertEqual([r['server_generation'] for r in rows], ['0', '1', '1', '1'])
                self.assertEqual([r['first_after_restart'] for r in rows], ['0', '1', '0', '0'])
                self.assertTrue(all(r['status'] == 'ok' for r in rows[1:]))
                with (output / 'results.csv').open() as stream:
                    summary = list(csv.DictReader(stream))
                self.assertEqual(summary[0]['status'], 'incomplete')
                self.assertEqual(summary[0]['median_execution_ms'], '')
                self.assertEqual(summary[1]['status'], 'ok')
                self.assertEqual(summary[1]['first_after_restart_runs'], '1')
                self.assertEqual(summary[1]['actual'], '6')

    def test_server_interfaces(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            args = SimpleNamespace(bin=path, database=path / 'db', timeout=3600, server_cli='auto')
            interface, command = bench.server_command(args)
            self.assertEqual(interface, 'legacy')
            self.assertEqual(command[0], str(path / 'mdb-server'))
            self.assertIn('--path-mode', command)
            (path / 'mdb').touch()
            interface, command = bench.server_command(args)
            self.assertEqual(interface, 'unified')
            self.assertEqual(command[:3], [str(path / 'mdb'), 'server', str(path / 'db')])
            self.assertNotIn('--path-mode', command)
            self.assertNotIn('--tensor-buffer', command)
            self.assertNotIn('--no-browser', command)
            self.assertEqual(command[command.index('--browser') + 1], 'false')
            args.server_cli = 'legacy'
            self.assertEqual(bench.server_command(args)[0], 'legacy')
            args.server_cli = 'unified'
            self.assertEqual(bench.server_command(args)[0], 'unified')

    def test_all_endpoint_shapes_and_independent_slots(self):
        cases = [
            ("?x1", "?x1", "?src ?dst", "?src <P31> ?dst"),
            ("<Q1>", "?x1", "?dst", "<Q1> <P31> ?dst"),
            ("?x1", "<Q2>", "?src", "?src <P31> <Q2>"),
            ("<Q1>", "<Q2>", "(1 AS ?exists)", "<Q1> <P31> <Q2>"),
        ]
        for source, target, projection, pattern in cases:
            with self.subTest(source=source, target=target):
                text = bench.Query(5, 1, source, "<P31>", target).sparql(endpoint_semantics='independent')
                self.assertIn("COUNT(*)", text)
                self.assertIn(f"SELECT DISTINCT {projection} WHERE", text)
                self.assertIn(pattern, text)

    def test_count_output_formats(self):
        for text in ('6', '?c\n-----\n6\n', '"c"\n"6"', '| ?c |\n+---+\n| 6 |'):
            self.assertEqual(bench.parse_count(text), 6)
        text = json.dumps({"results": {"bindings": [{"c": {"value": "9174069984"}}]}})
        self.assertEqual(bench.parse_count(text), 9174069984)

    def test_any_walks_all_endpoint_shapes(self):
        for source, target in [('?x1', '?x1'), ('<Q1>', '?x1'),
                               ('?x1', '<Q2>'), ('<Q1>', '<Q2>')]:
            with self.subTest(source=source, target=target):
                query = bench.Query(117, 1, source, '(<P279>/<P279>)', target)
                text = query.sparql('any-walks', endpoint_semantics='independent')
                left = '?src' if source.startswith('?') else source
                right = '?dst' if target.startswith('?') else target
                self.assertIn(f'{left} ANY WALKS (((<P279>/<P279>)) AS ?__rpq_path) {right}', text)
                self.assertIn('SELECT (COUNT(*) AS ?c)', text)
                self.assertNotIn('DISTINCT', text)
                self.assertEqual(text.count('SELECT'), 1)
        with self.assertRaises(ValueError):
            query.sparql('unknown')

    def test_sparql_preserves_original_variable_names_and_identity(self):
        cases = [('?x1', '?x1', '?x1'), ('?left', '?right', '?left ?right'),
                 ('<Q1>', '?obj', '?obj'), ('?sub', '<Q2>', '?sub'),
                 ('<Q1>', '<Q2>', '(1 AS ?exists)')]
        for source, target, projection in cases:
            with self.subTest(source=source, target=target):
                text = bench.Query(117, 1, source, '<P279>', target).sparql()
                self.assertIn(f'SELECT DISTINCT {projection} WHERE', text)
                self.assertIn(f'{source} <P279> {target} .', text)
                self.assertNotIn('?src', text)
                self.assertNotIn('?dst', text)
        with self.assertRaises(ValueError):
            bench.Query(1, 1, '?x', '<P1>', '?y').sparql(endpoint_semantics='unknown')

    def test_any_walks_preserves_identity_without_witness_collision(self):
        text = bench.Query(1, 1, '?__rpq_path', '<P1>', '?__rpq_path').sparql('any-walks')
        self.assertIn('?__rpq_path ANY WALKS', text)
        self.assertIn('AS ?__rpq_path_) ?__rpq_path .', text)

    def test_count_rejects_row_count_and_ambiguous_output(self):
        for text in ('Results: 1', '?c\n1\n2', '', '?c\ntimeout', '-1'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                bench.parse_count(text)

    def test_timing_units_and_missing_values(self):
        result = bench.parse_timings('Optimizer time : 200 us\nExecution time: 1.5 s.\n')
        self.assertEqual(result, dict(optimizer_ms=.2, execution_ms=1500))
        self.assertEqual(bench.parse_timings('Execution time: 5 ms.')['execution_ms'], 5)
        self.assertIsNone(bench.parse_timings('Execution: 123')['execution_ms'])
        with self.assertRaises(ValueError):
            bench.parse_timings('Execution: 1 ms\nExecution: 2 ms')

    def test_mdb_111_duration_labels(self):
        log = ('Results            : 1\n'
               'Parser duration    : 0.172564 ms\n'
               'Optimizer duration : 0.579267 ms\n'
               'Execution duration : 0.046617 ms\n')
        self.assertEqual(bench.parse_timings(log),
                         dict(optimizer_ms=.579267, execution_ms=.046617))
        # Ignore Parser duration; do not silently combine multiple requests.
        with self.assertRaises(ValueError):
            bench.parse_timings(log + log)

    def test_scientific_timing_notation(self):
        result = bench.parse_timings('Optimizer duration : 3.37553e-1 ms\n'
                                     'Execution duration : 1.40351e+06 ms\n')
        self.assertEqual(result, dict(optimizer_ms=.337553, execution_ms=1403510))
        self.assertEqual(bench.parse_timings('Execution: 1E3 us')['execution_ms'], 1)
        self.assertEqual(bench.parse_timings('Execution: .5e+1 ms')['execution_ms'], 5)
        with self.assertRaises(ValueError):
            bench.parse_timings('Execution: 1e999 ms')
        for text in ('Execution: -1e3 ms', 'Execution: 1e+ ms', 'Execution: nan ms'):
            self.assertIsNone(bench.parse_timings(text)['execution_ms'])

    @unittest.skipUnless((ROOT / 'wikidata-sparql-queries-mdb-safe-all_new.txt').is_file(),
                         'optional historical normalized workload is absent')
    def test_workload_normalized_and_unchanged_languages(self):
        queries = bench.load_queries(ROOT / 'wikidata-sparql-queries-mdb-safe-all_new.txt')
        original = {q.query_id: q for q in bench.load_queries(ROOT / 'wikidata-sparql-queries.txt')}
        self.assertEqual(len(queries), 644)
        for query in queries:
            old = original[query.query_id]
            self.assertEqual(query.expression, old.expression)
            self.assertEqual(query.kind, old.kind)
            for value, previous in ((query.source, old.source), (query.target, old.target)):
                if value.startswith('?'):
                    self.assertIn(value, ('?src', '?dst'))
                else:
                    self.assertEqual(value, previous)
            if query.kind == 'any-any':
                self.assertNotEqual(query.source, query.target)
        self.assertEqual(next(q for q in queries if q.query_id == 446).target, '<Q3231690>')

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'queries.txt'
            path.write_text('7,<Q1> <P1> ?x\n7,<Q1> <P2> ?x\n')
            with self.assertRaises(ValueError):
                bench.load_queries(path)

    def test_summary_excludes_warmup_and_uses_nearest_rank_p95(self):
        query = bench.Query(208, 200, '?src', '<P31>+', '?dst')
        rows = [dict(query_id=208, phase=phase, status='ok', actual=42,
                     execution_ms=value, optimizer_ms=None, query_ms='', client_wall_ms=value+1)
                for phase, value in [('warmup', 9999), ('measure', 1), ('measure', 2), ('measure', 3)]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'summary.csv'
            bench.write_summary(path, [query], rows, 3)
            with path.open() as stream:
                result, = csv.DictReader(stream)
            self.assertEqual(result['query_id'], '208')
            self.assertEqual(result['median_execution_ms'], '2')
            self.assertEqual(result['p95_execution_ms'], '3')
            self.assertEqual(result['median_optimizer_ms'], '')
            rows[0]['actual'] = 0
            bench.write_summary(path, [query], rows, 3)
            with path.open() as stream:
                result, = csv.DictReader(stream)
            self.assertEqual(result['status'], 'count_mismatch')
            self.assertEqual(result['actual'], '')

    def test_run_preserves_real_aggregate_not_results_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            log = path / 'server.log'
            log.write_text('old unrelated query\n')
            args = SimpleNamespace(results=path, client=Path('/unused/query'), timeout=1)

            def client(*unused, **kwargs):
                with log.open('a') as stream:
                    stream.write('Results: 1\nExecution duration : 2 ms.\n')
                return subprocess.CompletedProcess([], 0, stdout=b'?c\n----\n42\n', stderr=b'')

            with patch.object(bench.subprocess, 'run', side_effect=client):
                row = bench.run_query(args, bench.Query(7, 2, '?x', '<P1>', '?y'), 'measure', 1, log)
            self.assertEqual(row['status'], 'ok')
            self.assertEqual(row['actual'], 42)
            self.assertNotIn('old unrelated', (path / 'q7-measure-1.server.log').read_text())
            with patch.object(bench.subprocess, 'run', side_effect=subprocess.TimeoutExpired([], 1)):
                row = bench.run_query(args, bench.Query(7, 2, '?x', '<P1>', '?y'), 'measure', 2, log)
            self.assertEqual(row['status'], 'client_timeout')
            self.assertEqual(row['actual'], '')

    def test_prepare_only_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'out'
            args = ['unused', 'unused', str(ROOT / 'wikidata-sparql-queries.txt'),
                    '--endpoint-semantics', 'independent',
                    '--query', '208', '--prepare-only', '--results', str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(bench.main(args), 0)
            query = (output / 'queries/query-208.rq').read_text()
            self.assertIn('?src ((<P31>|<P279>))+ ?dst', query)
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['query_ids'], [208])
            self.assertEqual(manifest['query_mode'], 'distinct')
            self.assertEqual(manifest['endpoint_semantics'], 'independent')
            self.assertIn('SELECT DISTINCT', query)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.main(args)

    def test_original_q117_default_distinct_preserves_same_variable(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ('sparql', 'independent'):
                output = Path(directory) / mode
                args = ['unused', 'unused', str(ROOT / 'wikidata-sparql-queries.txt'),
                        '--query', '117', '--prepare-only', '--results', str(output)]
                if mode == 'independent':
                    args += ['--endpoint-semantics', mode]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(bench.main(args), 0)
                text = (output / 'queries/query-117.rq').read_text()
                manifest = json.loads((output / 'manifest.json').read_text())
                self.assertEqual(manifest['endpoint_semantics'], mode)
                self.assertEqual(manifest['same_variable_query_ids'], [117])
                self.assertEqual(text.count('<P279>'), 6)
                self.assertNotIn('ANY WALKS', text)
                if mode == 'sparql':
                    self.assertIn('SELECT DISTINCT ?x1 WHERE', text)
                    self.assertNotIn('SELECT DISTINCT ?x1 ?x1', text)
                    self.assertEqual(text.count('?x1'), 3)
                    self.assertNotIn('?src', text)
                    self.assertNotIn('?dst', text)
                else:
                    self.assertIn('SELECT DISTINCT ?src ?dst WHERE', text)

    def test_prepare_any_walks_records_mode_and_exact_q117(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'out'
            args = ['unused', 'unused', str(ROOT / 'wikidata-sparql-queries.txt'),
                    '--endpoint-semantics', 'independent',
                    '--query', '117', '--query-mode', 'any-walks', '--prepare-only', '--results', str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(bench.main(args), 0)
            text = (output / 'queries/query-117.rq').read_text()
            self.assertEqual(text.count('<P279>'), 6)
            self.assertIn('?src ANY WALKS', text)
            self.assertIn('AS ?__rpq_path) ?dst', text)
            self.assertNotIn('DISTINCT', text)
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['query_mode'], 'any-walks')
            self.assertIn('overhead', manifest['path_witness'])

    def test_client_failure_and_missing_timing_are_not_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            log = path / 'server.log'
            log.write_text('')
            args = SimpleNamespace(results=path, client=Path('/unused/query'), timeout=1)
            query = bench.Query(3, 1, '<Q1>', '<P1>', '?x')
            for code, output in [(2, b'0'), (0, b'42')]:
                response = subprocess.CompletedProcess([], code, stdout=output, stderr=b'error')
                with patch.object(bench.subprocess, 'run', return_value=response):
                    row = bench.run_query(args, query, 'measure', code, log)
                self.assertEqual(row['status'], 'error')
                self.assertTrue(row['error'])

    def test_main_full_passes_and_server_cleanup_with_fake_client(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'mdb-server').touch()
            (path / 'query').touch()
            queries = path / 'input.txt'
            queries.write_text('208,?x1 <P31>+ ?x1\n63,<Q1> <P2> <Q2>\n')
            output = path / 'output'
            args = [str(path), str(path), str(queries), '--client', str(path / 'query'),
                    '--results', str(output), '--count', '3', '--warmup', '1',
                    '--query-mode', 'any-walks']

            def client(command, **kwargs):
                with (output / 'mdb_paths.log').open('a') as log:
                    log.write('Optimizer time : 1e-1 ms\nExecution time : 2E0 ms\n')
                number = '42' if command[-1].endswith('208.rq') else '1'
                return subprocess.CompletedProcess(command, 0, stdout=number.encode(), stderr=b'')

            with patch.object(bench.socket, 'socket') as sock, \
                    patch.object(bench.subprocess, 'Popen') as server, \
                    patch.object(bench, 'wait_server'), \
                    patch.object(bench.subprocess, 'run', side_effect=client), \
                    contextlib.redirect_stdout(io.StringIO()):
                sock.return_value.__enter__.return_value.connect_ex.return_value = 111
                server.return_value.poll.return_value = None
                self.assertEqual(bench.main(args), 0)
                server.return_value.terminate.assert_called_once()
            with (output / 'runs.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual(sum(r['phase'] == 'warmup' for r in rows), 2)
            with (output / 'results.csv').open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual([r['query_id'] for r in summary], ['208', '63'])
            self.assertEqual([r['actual'] for r in summary], ['42', '1'])
            self.assertTrue(all(r['status'] == 'ok' for r in summary))
            self.assertEqual(json.loads((output / 'manifest.json').read_text())['query_mode'], 'any-walks')
            for path in (output / 'queries').glob('*.rq'):
                self.assertIn('ANY WALKS', path.read_text())
                self.assertNotIn('DISTINCT', path.read_text())


if __name__ == '__main__':
    unittest.main()
