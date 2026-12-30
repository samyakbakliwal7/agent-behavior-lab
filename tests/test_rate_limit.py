import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_behavior_lab import runner, study
from research import rate_limit as rl


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run = Path(folder.name)
        self.cfg = study.plan(True)
        self.seed, self.model = self.cfg["schedule"][0]
        study.write_json(self.run / "run_config.json", self.cfg)
        self.start = dict(seed=self.seed, model=self.model, event="reserve", attempt=1, synthetic=False,
                          amount="0.02", route=self.cfg["routes"][self.model])
        self.path = self.run / "requests.jsonl"
        self.path.write_text(json.dumps(self.start) + "\n")
        final = runner.session_paths(self.run, self.model, 0)["summary"]
        self.stage = self.run / "attempts" / final.stem / "1"
        self.partial = runner.session_paths(self.stage, self.model, 0)["summary"].with_suffix(".incomplete.json")
        self.partial.parent.mkdir(parents=True)
        study.write_json(self.partial, dict(seed=self.seed, model=self.model, steps=0,
                                          end_reason="api_error", error=rl.REJECTED+"\nSee details"))
        self.usage = dict(usage=0, byok_usage=0, limit_remaining=12, limit=12,
                          limit_reset=None, include_byok_in_limit=True)

    def recover(self):
        with patch.object(rl, "offline", return_value=False), patch.object(rl.time, "sleep"), \
                patch.object(rl.httpx, "get") as get:
            get.return_value.raise_for_status.return_value.json.return_value = {"data": self.usage}
            rl.reconcile(self.run, self.cfg, "dummy")

    def test_binary_balance_requires_exact_component_charges(self):
        start = dict(self.start, amount="4")
        end = dict(start, event="settle", provider=start["route"]["provider"],
                   cost="1.967757360", combined_cost="3.863052790",
                   usage=dict(is_byok=True, cost_details=dict(upstream_inference_cost="1.895295430")))
        rows = [start, end, self.start]
        data = dict(self.usage, usage=1.96775736, byok_usage=1.89529543)
        for balance in ("8.136947210", "8.136947209999999"):
            data["limit_remaining"] = balance
            self.assertEqual(rl.compare(rows, data)["remaining"], balance)
        for change in [dict(limit_remaining="8.136947209"), dict(usage="1.967757361"),
                       dict(byok_usage="1.895295431"), dict(include_byok_in_limit=False)]:
            with self.subTest(change=change), self.assertRaises((ValueError, study.LLMError)):
                rl.compare(rows, dict(data, **change))

    def test_combined_charges_subtracted_together(self):
        start = dict(self.start, amount="5")
        end = dict(start, event="settle", provider=start["route"]["provider"],
                   cost="2.212588745", combined_cost="4.438050280",
                   usage=dict(is_byok=True, cost_details=dict(upstream_inference_cost="2.225461535")))
        rows = [start, end, self.start]
        data = dict(self.usage, usage=2.212588745, byok_usage=2.225461535,
                    limit_remaining=7.561949719999999)
        self.assertEqual(rl.compare(rows, data)["remaining"], "7.561949719999999")
        for change in [dict(limit_remaining="7.561949719999998"),
                       dict(usage="2.212588746", byok_usage="2.225461534")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                rl.compare(rows, dict(data, **change))

    def test_reject_duplicate_settlement(self):
        original = self.path.read_bytes()
        self.recover()
        self.assertTrue((self.stage / "failed.json").exists())
        self.assertTrue(self.path.read_bytes().startswith(original))
        with self.assertRaises(ValueError):
            self.recover()
        self.assertEqual(len(self.path.read_bytes().splitlines()), 2)

    def test_uncertain_billing_or_transport_stops(self):
        original = self.path.read_bytes()
        self.usage.update(usage=.01, limit_remaining=11.99)
        with self.assertRaises(ValueError):
            self.recover()
        self.usage.update(usage=0, limit_remaining=12)
        self.partial.write_text(self.partial.read_text().replace("429 Too Many Requests", "500 Server Error"))
        with self.assertRaises(ValueError):
            self.recover()
        self.assertEqual(original, self.path.read_bytes())
        self.assertFalse((self.stage / "failed.json").exists())
