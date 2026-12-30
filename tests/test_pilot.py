"""Offline pilot checks. All HTTP is intercepted."""
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from agent_behavior_lab import pilot
from agent_behavior_lab.llm import LLMError


class PilotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.route = dict(context=100000, tag="test", provider="Test", prompt="1", completion="1")

    def test_key(self):
        self.assertEqual(pilot.check_key(dict(limit=2, limit_remaining=1)), 1)
        self.assertEqual(pilot.check_key(dict(limit=3, limit_remaining=3)), 3)
        self.assertEqual(pilot.LIMIT, Decimal("2"))
        for limit, remaining, reset in [(4, 1, None), (None, None, None), (2, 0, None), (2, 2, "monthly")]:
            with self.assertRaises(LLMError):
                pilot.check_key(dict(limit=limit, limit_remaining=remaining, limit_reset=reset))

    def test_pending_and_cap(self):
        path = self.path / "requests.jsonl"
        ledger = pilot.Ledger(path, Decimal("2"))
        ledger.reserve("test", self.route)
        with self.assertRaises(LLMError):
            pilot.Ledger(path, Decimal("2"))
        with self.assertRaises(LLMError):
            ledger.settle(dict(usage={"cost": 1}))
        ledger.settle(dict(id="x", provider="Test", model="test", usage={"cost": .1}))
        resumed = pilot.Ledger(path, Decimal("2"))
        self.assertEqual(resumed.total, Decimal(".1"))
        with self.assertRaises(LLMError):
            resumed.reserve("test", {**self.route, "context": 1900000})
        with self.assertRaises(LLMError):
            pilot.Ledger(path, Decimal(".01")).reserve("test", self.route)

    def test_linked_costs_survive_resume(self):
        path = self.path / "ledger"
        ledger = pilot.Ledger(path, Decimal("3"))
        ledger.reserve("test", self.route)
        ledger.settle(dict(id="x", model="test", provider="Test", usage={
            "cost": .001, "is_byok": True, "cost_details": {"upstream_inference_cost": .05}}))
        self.assertEqual(ledger.total, Decimal(".051"))
        self.assertEqual(pilot.Ledger(path, Decimal("3")).total, ledger.total)

    def test_default_no_key_or_inference(self):
        with patch("sys.argv", ["pilot"]), patch.object(pilot, "discover", return_value={}), \
                patch.object(pilot.runner, "load_api_key") as key, patch.object(pilot, "execute") as execute:
            pilot.main()
            key.assert_not_called()
            execute.assert_not_called()

    def test_full_pilot_and_resume(self):
        routes = {mid: self.route for mid in pilot.panel()}

        async def fake(url, *, json, headers):
            self.assertEqual(json["provider"]["only"], ["test"])
            self.assertFalse(json["provider"]["allow_fallbacks"])
            self.assertEqual(json["provider"]["max_price"]["request"], 0)
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "id": "example", "provider": "Test", "model": json["model"], "usage": {"cost": .001},
                "choices": [{"message": {"tool_calls": [{"id": "close", "function":
                             {"name": "close_app", "arguments": "{}"}}]}}]})

        with patch.object(pilot, "RUN", self.path), patch.object(pilot, "offline", return_value=False), \
                patch.object(httpx.AsyncClient, "post", AsyncMock(side_effect=fake)) as post, \
                patch.object(pilot.runner, "say"):
            for _ in range(2):
                pilot.execute(routes, "dummy-secret", Decimal("2"))
            self.assertEqual(post.await_count, 36)
            self.assertEqual(len(list(self.path.glob("sessions/*.summary.json"))), 36)
            for file in self.path.rglob("*.json*"):
                self.assertNotIn("dummy-secret", file.read_text())
