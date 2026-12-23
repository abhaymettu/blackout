"""Small synthetic checks of the experiment report. No performance evidence."""

from pathlib import Path
import tempfile
import json
import unittest
from contextlib import redirect_stdout
import io
from unittest import mock

import audit
import published
import show


class AuditTests(unittest.TestCase):
    def test_stop(self):
        rows = [
            [1, 0, 0],
            [2, 0, 1024],
            [3, 100, 924],
            [4, 400, 624],
            [5, 500, 524],
        ]
        trial = dict(solved_by_turn=[0, 100, 300, 100], exhausted=524)
        proof = dict(
            verified=True,
            ipc_pending=True,
            pid=11,
            supervisor=22,
            threads_at_stop=16,
            threads_at_completion=16,
            n=1024,
            start_ns=10,
            stop_ns=20,
            ipc_complete_ns=60,
            resume_ns=65,
            at_stop=[1, [rows[0]]],
            completed=[5, rows],
            samples=[[30, 2, rows[1]], [45, 3, rows[2]]],
        )
        audit.check_stop(proof, trial)
        for delta in (
            dict(ipc_pending=False),
            dict(threads_at_completion=15),
            dict(pid=22),
            dict(stop_ns=5),
            dict(resume_ns=55),
            dict(at_stop=[2, rows[:2]]),
            dict(at_stop=[1, [[7, 0, 0]]]),
            dict(completed=[5, rows[:-1]]),
            dict(completed=[5, rows[:4] + [[1, 500, 524]]]),
            dict(completed=[5, rows[:4] + [[5, 501, 523]]]),
            dict(samples=[[30, 2, rows[2]]]),
            dict(samples=[[70, 2, rows[1]]]),
            dict(samples=proof["samples"][::-1]),
        ):
            with self.subTest(delta=delta), self.assertRaises(AssertionError):
                audit.check_stop(dict(proof, **delta), trial)

    def test_transport(self):
        nonce = "fresh ♥ ₁"
        ids = audit.seeds(nonce)
        ref = dict(nonce=nonce, seeds=ids)
        audit.bind_seeds(ids, ref)
        for bad in (
            list(map(float, ids)),
            [int(float(i)) for i in ids],
            ids[::-1],
            ids[:-1],
            ids[1:] + ids[1:2],
        ):
            with self.assertRaises(AssertionError):
                audit.bind_seeds(bad, ref)
            with self.assertRaises(AssertionError):
                audit.bind_seeds(bad, dict(ref, seeds=bad))
        with self.assertRaises(AssertionError):
            audit.bind_seeds(ids, dict(ref, nonce=nonce + "!"))

    def test_launch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.json"
            launch = dict(cat="cuda_runtime", name="cudaGraphLaunch")

            def trace(calls):
                path.write_text(json.dumps(dict(traceEvents=calls)))
                return audit.api_trace(path)

            self.assertEqual(trace([launch]), "cudaGraphLaunch")
            for calls in (
                [],
                [launch, launch],
                [launch, dict(cat="cuda_driver", name="cuMemcpyDtoHAsync")],
                [launch, dict(cat="gpu_memcpy", name="copy")],
                [launch, dict(cat="cuda_runtime", name="cudaLaunchHostFunc")],
            ):
                with self.assertRaises(AssertionError):
                    trace(calls)

    def test_denominators(self):
        rows = [
            dict(
                resident=i,
                seed=i + 100,
                stepped=i,
                host=75,
                attempts=4096,
                solved_by_turn=[0, 0, 0, 0],
                exhausted=1024,
                same_as_previous=0,
                feedback_control=dict(
                    only_real=0, only_control=0, both=0, neither=1024, changed_lanes=0
                ),
            )
            for i in range(1, 21)
        ]
        s = audit.summarize(rows)
        self.assertEqual(s["n"], 20480)
        self.assertEqual(s["p95"], 19)
        self.assertEqual(s["worst_seed"], 120)
        self.assertEqual(s["worst_ratio"], 3.75)
        self.assertAlmostEqual(s["ratio"], 1500 / 210)

    def test_published(self):
        """The figures quoted in README and REPORT, from the shipped records."""
        expected = {
            ("a100", "panel"): (7.342, 4.094, [0, 2240, 7679, 1129]),
            ("g4", "panel"): (9.386, 2.980, [0, 2096, 7669, 1157]),
            ("g4", "other"): (2.422, 2.401, [0, 2097, 7669, 1158]),
            ("l4", "panel"): (2.614, 15.999, [0, 2213, 7739, 1226]),
        }
        for run, (speedup, p95, solves) in expected.items():
            _, s = published.bound(*run)
            self.assertEqual((round(s["ratio"], 3), round(s["p95"], 3)), (speedup, p95))
            self.assertEqual(s["solves"], solves)
        narrow = [r for r in published.arms() if r["bits"] == 24]
        for feedback, solved in dict(
            full=[561, 568, 596],
            counterexample_hidden=[554, 549, 586],
            unit_tests_hidden=[0, 0, 0],
            both_hidden=[0, 0, 0],
        ).items():
            self.assertEqual(published.solved(narrow, feedback), solved)

    def test_recording(self):
        out = io.StringIO()
        with mock.patch.object(show.time, "sleep"), redirect_stdout(out):
            show.recording(published.RESULTS / "a100")
        text = out.getvalue()
        self.assertIn("16 stopped threads", text)
        self.assertIn("563 solved   461 exhausted   all threads still stopped", text)
        self.assertIn("turn 4 *60^29-30*66*89-97+21*14 PASS", text)


if __name__ == "__main__":
    unittest.main()
