"""Offline validation of the operational resume check. No live key or model calls."""
import contextlib
import io
from decimal import Decimal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from agent_behavior_lab import pilot, study
from research import collect, preflight

GLM = "z-ai/glm-5.3-flash"


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.row = pilot.panel()[GLM]
        self.route = study.plan(True)["routes"][GLM]
        self.wafer = dict(tag="wafer/us", provider_name="Wafer", status=0, context_length=1048576,
                          pricing=dict(prompt="0.000000042", completion="0.000000184"),
                          supported_parameters=["max_tokens", "tools"])
        self.other = dict(self.wafer, tag="open-inference/fp4", provider_name="OpenInference")
        self.ranked = pilot.select(self.row, [self.wafer, self.other])

    def test_registered_wafer_is_unchanged(self):
        self.assertEqual(self.ranked["tag"], self.other["tag"])
        self.assertTrue(preflight.wafer_price_tie(self.row, [self.wafer, self.other], self.ranked, self.route))
        self.assertEqual(self.route["tag"], "wafer/us")

    def test_whole_catalog_requires_same_version_and_original_provider(self):
        routes = study.plan(True)["routes"]
        versions = {m: row["canonical_slug"] for m, row in pilot.panel().items()}
        endpoints = {
            m: [dict(tag=r["tag"], provider_name=r["provider"], status=0,
                     context_length=r["context"], supported_parameters=["tools", "max_tokens"],
                     pricing={k: str(Decimal(r[k]) / 1_000_000) for k in ("prompt", "completion")})]
            for m, r in routes.items()
        }
        endpoints[GLM].append(self.other)

        def respond(path):
            if path == "models":
                data = [dict(id=m, canonical_slug=v) for m, v in versions.items()]
            else:
                m = path.removeprefix("models/").removesuffix("/endpoints")
                data = dict(id=m, endpoints=endpoints[m])
            return httpx.Response(200, json={"data": data}, request=httpx.Request("GET", "https://example.test"))

        with patch.object(preflight, "offline", return_value=False), patch("httpx.Client") as client, \
                contextlib.redirect_stdout(io.StringIO()):
            client.return_value.__enter__.return_value.get.side_effect = respond
            self.assertEqual(preflight.catalog_check(resume_routes=routes), [GLM])
            with self.assertRaisesRegex(ValueError, "Catalog drift"):
                preflight.catalog_check()
            with patch.dict(versions, {GLM: "different-version"}), self.assertRaisesRegex(ValueError, "Catalog drift"):
                preflight.catalog_check(resume_routes=routes)
            luna = endpoints["openai/gpt-6-luna"]
            luna.append(dict(luna[0], tag="amazon-bedrock/global", provider_name="Amazon Bedrock"))
            luna[0]["status"] = -2
            with self.assertRaisesRegex(ValueError, "Catalog drift"):
                preflight.catalog_check(resume_routes=routes)

    def test_drift_or_ambiguous_route_stops(self):
        for diff in [dict(status=-2), dict(tag="wafer/us/fast"), dict(service_tier="flex"),
                     dict(provider_name="Other"), dict(context_length=4096),
                     dict(supported_parameters=["tools"]), dict(supported_parameters=["max_tokens"]),
                     dict(pricing=dict(self.wafer["pricing"], request="0.0001")),
                     dict(pricing=dict(self.wafer["pricing"], prompt="0.000000041"))]:
            with self.subTest(diff=diff):
                self.assertFalse(preflight.wafer_price_tie(self.row, [dict(self.wafer, **diff), self.other],
                                                          self.ranked, self.route))
        for endpoints in ([self.other], [self.wafer, self.wafer, self.other]):
            self.assertFalse(preflight.wafer_price_tie(self.row, endpoints, self.ranked, self.route))
        for diff in [dict(prompt="0"), dict(tag="unexpected"), dict(provider="Different")]:
            self.assertFalse(preflight.wafer_price_tie(self.row, [self.wafer, self.other],
                                                      dict(self.ranked, **diff), self.route))

    def test_only_resume_can_accept_same_tie_twice(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(collect, "RUN", Path(tmp)), \
                patch.object(collect, "offline", return_value=False), \
                patch.object(study, "REGISTRATION", "https://osf.io/example/"), \
                patch.object(study, "APPROVED_LIMIT", collect.study_key.MAX_LIMIT), \
                patch.object(preflight, "catalog_check") as catalog, \
                patch.object(collect.runner, "load_api_key", return_value="fake"), \
                patch.object(collect.study_key, "check_key", return_value=(12, 8)), \
                patch.object(study, "live_access") as standard, contextlib.redirect_stdout(io.StringIO()):
            cfg = study.plan(True)
            study.write_json(Path(tmp) / "run_config.json", cfg)
            catalog.return_value = [GLM]
            with self.assertRaises(RuntimeError):
                collect.checked_access(cfg, False)
            self.assertEqual(collect.checked_access(cfg, True), ("fake", 8))
            catalog.side_effect = [[GLM], []]
            with self.assertRaises(RuntimeError):
                collect.checked_access(cfg, True)
            catalog.side_effect = [[], [GLM]]
            collect.checked_access(cfg, True)
            standard.assert_called_once_with(cfg)
            collect.study_key.check_key.return_value = (10, 8)
            with self.assertRaises(RuntimeError):
                collect.checked_access(cfg, True)
