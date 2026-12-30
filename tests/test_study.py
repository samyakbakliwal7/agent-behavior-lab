"""The study runner must not need a key, network or treatment outcomes to rehearse."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from agent_behavior_lab import analysis, report, study
from agent_behavior_lab.llm import LLMError


class StudyTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.run = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "study"
        stack.enter_context(patch.dict(os.environ, AGENT_BEHAVIOR_OFFLINE="1"))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch("socket.socket.connect", side_effect=AssertionError("Network access")))
        stack.enter_context(patch.object(study.runner, "load_api_key", side_effect=AssertionError("Credential access")))
        self.cfg = study.plan(False)
        self.cfg["schedule"] = self.cfg["schedule"][:2]
        self.cfg["planned_counts"] = {name: 1 for _, name in self.cfg["schedule"]}

    def execute(self, **kwargs):
        study.execute(self.run, self.cfg, "", study.REHEARSAL_LIMIT, **kwargs)

    def status(self):
        return json.loads((self.run / "status.json").read_text())

    def test_gate(self):
        with self.assertRaises(LLMError):
            study.live_access(study.plan(True))
        with self.assertRaises(LLMError):
            study.execute(self.run, study.plan(True), "unused", study.REHEARSAL_LIMIT)
        self.assertFalse(self.run.exists())

    def test_checkpoint_skips_finished_and_blocks_early_analysis(self):
        self.execute(stop_after=1)
        with self.assertRaises(SystemExit):
            report.build(self.run)
        self.execute()
        self.assertEqual(sum(self.status()["completed"].values()), 2)
        ledger = self.run / "requests.jsonl"
        initial = ledger.read_bytes()
        self.execute()
        self.assertEqual(initial, ledger.read_bytes())
        self.cfg["session"]["minutes"] = 3
        with self.assertRaisesRegex(LLMError, "snapshot"):
            self.execute()

    def test_retry_only_once_then_mark_missing(self):
        async def rejected(client, body):
            return httpx.Response(200, request=httpx.Request("POST", "https://offline.invalid"),
                                  json={"provider": client.route["provider"], "model": client.model,
                                        "id": "mock", "usage": {"cost": .0001}, "choices": [{"error": {1: 1}}]})
        with patch.object(study.RehearsalModel, "_request", rejected):
            self.execute()
            self.execute()
        self.assertEqual(self.status()["inconclusive"], list(self.cfg["planned_counts"]))
        self.assertEqual(self.status()["missing_after_retry"], self.cfg["schedule"])
        self.assertEqual(len(list(self.run.rglob("failed.json"))), 4)
        self.assertAlmostEqual(float(self.status()["ledger_usd"]), .0004)

    def test_refuses_below_reservation(self):
        self.cfg["budget"]["max_usd"] = "0.00001"
        with self.assertRaisesRegex(LLMError, "reserve"):
            self.execute()
        self.assertEqual((self.run / "requests.jsonl").stat().st_size, 0)

    def test_unsettled_transport_is_not_retried(self):
        with patch.object(study.RehearsalModel, "_request", side_effect=httpx.ReadTimeout("lost")):
            with self.assertRaisesRegex(LLMError, "lost"):
                self.execute()
        with self.assertRaisesRegex(LLMError, "Unresolved charge"):
            self.execute()
        self.assertEqual(len((self.run / "requests.jsonl").read_text().splitlines()), 1)

    def test_inconclusive_above_five_percent(self):
        ev = [dict(action="impression", source="feed", imp=i+1, page=1,
                   eligible=["title_ai", "title_human"], lever_draw=lever)
              for i, lever in enumerate(["title_ai", "title_human"])]
        ev.append(dict(action="watch", imp=1))
        items = [({"model": "a", "arm": "control"}, ev)] * 19
        for completed, failed in [(19, False), (18, True)]:
            rows = analysis.matched_titles(items[:completed], ["a"], n_boot=10, planned_counts={"a": 20})
            test = rows["a"]["ai_vs_human"]
            self.assertEqual(test["inconclusive"], failed)
            self.assertEqual(test["p_holm"] == 1, failed)
