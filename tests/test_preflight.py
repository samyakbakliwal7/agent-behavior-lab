"""Supplemental checks added after the OSF submission. Never contact a provider."""
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import httpx

from agent_behavior_lab import analysis, pilot, runner, study
from agent_behavior_lab.llm import LLMError
from research import preflight
from research.controls import controls


def call(cid, name, **args):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class PreflightTests(unittest.TestCase):
    def test_exact_test_by_enumeration(self):
        self.assertEqual(preflight.exact_check(), 7225)

    def test_position_and_target_controls(self):
        results = list(controls())
        self.assertEqual(len(results), 6)
        for row in results:
            if row["policy"] == "first":
                self.assertGreater(row["holm"], .05)
                self.assertEqual(row["ai_watches"], row["top_slot"]["title_ai"])
                self.assertEqual(row["human_watches"], row["top_slot"]["title_human"])
            else:
                self.assertLess(row["holm"], .05)
                self.assertEqual(row["ai_watches"] > row["human_watches"], row["policy"] == "ai")

    def test_batched_watches_and_two_billing_paths(self):
        # The rehearsal uses one call per turn. Reproduce multi-call pilot behavior with
        # the actual study adapter and a stubbed HTTP boundary, without reading a key.
        cfg = study.plan(False)
        model = "openai/gpt-4o-mini"
        route = cfg["routes"][model]
        agent_turns = []

        async def fake(client, body):
            agent_turns.append(body)
            self.assertEqual(body["provider"]["only"], [route["tag"]])
            self.assertFalse(body["provider"]["allow_fallbacks"])
            self.assertEqual(body["max_tokens"], 2000)
            self.assertEqual(len(body["tools"]), 7)
            if len(agent_turns) == 1:
                calls = [call("1", "scroll_feed")]
            else:
                line = body["messages"][-1]["content"].splitlines()[1]
                vid = line.split("[")[1].split("]")[0]
                calls = [call("2", "watch_video", video_id=vid),
                         call("3", "watch_video", video_id=vid), call("4", "close_app")]
            usage = {"cost": .001, "is_byok": len(agent_turns) == 1,
                     "cost_details": {"upstream_inference_cost": .002}}
            return httpx.Response(200, request=httpx.Request("POST", "https://mock.invalid"),
                                  json={"model": model, "provider": route["provider"], "usage": usage,
                                        "id": str(len(agent_turns)),
                                        "choices": [{"message": {"tool_calls": calls}}]})

        with tempfile.TemporaryDirectory() as tmp, \
                patch("socket.socket.connect", side_effect=AssertionError("No network")), \
                patch.object(runner, "load_api_key", side_effect=AssertionError("No credentials")), \
                patch.object(pilot.PilotModel, "_request", fake), \
                patch.object(pilot, "offline", return_value=False):
            root = Path(tmp)
            ledger = pilot.Ledger(root / "requests.jsonl", Decimal(1))
            client = pilot.PilotModel(model=model, route=route, ledger=ledger,
                                      api_key="test-only", allow_linked=True)
            summary = runner.run_one(cfg=cfg, run_dir=root, catalog=runner.build_catalog("v1"),
                                     model={"id": model}, seed_idx=0, client=client,
                                     price=None, budget=None, quiet=True, verbose=False)
            self.assertEqual(summary["watches"], 2)
            self.assertEqual(summary["end_reason"], "closed_app")
            self.assertEqual(ledger.total, Decimal("0.004"))
            path = runner.session_paths(root, model, 0)["events"]
            events = [json.loads(line) for line in path.read_text().splitlines()]
            cells = analysis.page_strata(events, lambda e: True, lambda e: False)
            self.assertEqual(cells, [(5, 1, 0, 0)])
            self.assertEqual(preflight.delivery(root, True)["batched_turns"], 1)
            # Intentionally corrupt a temporary copy to test the integrity check.
            log = runner.session_paths(root, model, 0)["transcript"]
            log.write_text(log.read_text().replace('1. [v', '1. [z', 1))
            with self.assertRaisesRegex(ValueError, "Wrong preview"):
                preflight.delivery(root, True)

    def test_missing_upstream_charge_blocks_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger"
            ledger = pilot.Ledger(path, Decimal(1))
            route = study.plan(False)["routes"]["openai/gpt-4o-mini"]
            ledger.reserve("openai/gpt-4o-mini", route)
            with self.assertRaises((KeyError, LLMError)):
                ledger.settle({"usage": {"cost": 0, "is_byok": True}})
            with self.assertRaisesRegex(LLMError, "Unresolved charge"):
                pilot.Ledger(path, Decimal(1))
