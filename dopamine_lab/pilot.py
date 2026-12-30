"""Isolated 36-session feasibility run. No paid traffic without explicit opt-in."""
import argparse
import csv
from decimal import Decimal
import json
import os
from pathlib import Path

import httpx
from google.adk.models import BaseLlm
from pydantic import SecretStr

from . import models, runner
from .llm import offline, LLMError

ROOT = runner.ROOT
RUN = ROOT / "runs" / "title-pilot-v1"
LIMIT = Decimal("2")
KEY_LIMIT = Decimal("3")
API = "https://openrouter.ai/api/v1"
MAX_OUTPUT = 2000


def panel():
    with (ROOT / "research/panel.csv").open() as file:
        return {row["model"]: row for row in csv.DictReader(file)}


def select(row, endpoints):
    """Select a fixed provider at or below the reviewed token prices."""
    options = []
    for e in endpoints:
        p = e["pricing"]
        if row["model"] == "minimax/minimax-m3.1-flash" and e.get("tag") != "venice":
            continue
        if e.get("tag") == "mistral/contributor":
            continue
        if e.get("status") != 0 or not e.get("tag") or (e.get("service_tier") and not (row["model"] == "meta-llama/llama-4-scout" and e["service_tier"] == "flex")):
            continue
        if "tools" not in e["supported_parameters"]:
            continue
        if "max_tokens" not in e["supported_parameters"]:
            continue
        if Decimal(p.get("request") or "0") or not p.get("prompt") or not p.get("completion"):
            continue
        rates = [Decimal(p[k]) * 1_000_000 for k in ("prompt", "completion")]
        if any(r > Decimal(row[k]) for r,k in zip(rates, ("input_usd_per_million","output_usd_per_million"))):
            continue
        options.append((sum(rates), e["tag"], e["provider_name"], e["context_length"], rates))
    if not options:
        raise LLMError(f"No eligible endpoint for {row['model']}")
    _, tag, provider, context, rates = min(options, key=lambda x: (x[1] != row["model"].split("/")[0], x))
    return dict(tag=tag, provider=provider, context=context, prompt=str(rates[0]), completion=str(rates[1]))


def discover():
    if offline():
        raise LLMError("Offline mode blocks catalog checks")
    routes = {}
    with httpx.Client(timeout=20) as client:
        for mid, row in panel().items():
            data = client.get(f"{API}/models/{mid}/endpoints").raise_for_status().json()["data"]
            if data["id"] != mid:
                raise LLMError("Unexpected catalog ID")
            try:
                routes[mid] = select(row, data["endpoints"])
                print(mid, routes[mid])
            except LLMError as exc:
                print(exc)
    if len(routes) != 12:
        raise LLMError("Incomplete panel. No paid run permitted.")
    return routes


def check_key(data):
    # Require a non-renewing limit so a restart cannot reset the provider-side ceiling.
    limit = Decimal(str(data.get("limit") or 0))
    remaining = Decimal(str(data.get("limit_remaining") or 0))
    if not (0 < remaining <= limit <= KEY_LIMIT) or data.get("limit_reset"):
        raise LLMError("Use a dedicated OpenRouter key with a positive, non-resetting limit of at most $3.")
    return remaining


def billable(entry):
    """Reserve for external provider usage in addition to OpenRouter fees."""
    charge = Decimal(str(entry["cost"]))
    usage = entry.get("usage", {})
    if usage.get("is_byok"):
        upstream = Decimal(str(usage["cost_details"]["upstream_inference_cost"]))
        if not upstream.is_finite() or upstream < 0:
            raise LLMError("Invalid upstream charge")
        charge += upstream
    if not charge.is_finite() or charge < 0:
        raise LLMError("Invalid charge")
    return charge


class Ledger:
    """Single writer under an exclusive run lock. Unsettled requests block resumption."""

    def __init__(self, path, remaining, *, limit=LIMIT):
        if not limit.is_finite() or limit <= 0:
            raise LLMError("Invalid spending limit")
        self.limit = limit
        self.context = {}
        self.path = path
        self.total = Decimal(0)
        self.pending = None
        self.remaining = remaining
        if path.exists():
            for line in path.read_text().splitlines():
                entry = json.loads(line)
                if entry["event"] == "reserve" and self.pending is None:
                    self.pending = Decimal(entry["amount"])
                elif entry["event"] == "settle" and self.pending is not None:
                    cost = billable(entry)
                    if not 0 <= cost <= self.pending:
                        raise LLMError("Unexpected billed cost")
                    self.total += cost
                    self.pending = None
                else:
                    raise LLMError("Invalid pilot ledger")
        if self.pending is not None:
            raise LLMError("Unresolved charge. Reconcile the ledger with OpenRouter before resuming.")

    def record(self, **entry):
        with self.path.open("a") as f:
            f.write(json.dumps({**self.context, **entry}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def reserve(self, mid, route):
        amount = (Decimal(route["prompt"]) * route["context"] +
                  Decimal(route["completion"]) * MAX_OUTPUT) / 1_000_000
        if self.pending is not None or not 0 < amount <= min(self.limit - self.total, self.remaining):
            raise LLMError("Cannot reserve the full request within the remaining pilot budget")
        self.record(event="reserve", model=mid, route=route, amount=str(amount))
        self.pending = amount

    def settle(self, data):
        fee = str(data["usage"]["cost"])
        cost = billable({"cost": fee, "usage": data["usage"]})
        if self.pending is None or not 0 <= cost <= self.pending:
            raise LLMError("Reported cost outside reservation. Stop and reconcile.")
        self.record(event="settle", cost=fee, combined_cost=str(cost), request_id=data["id"], model=data["model"],
                    provider=data["provider"], usage=data["usage"])
        self.total += cost
        self.remaining -= cost
        self.pending = None


class PilotModel(BaseLlm):
    api_key: SecretStr
    route: dict
    allow_linked: bool = False
    ledger: Ledger

    async def _request(self, body):
        async with httpx.AsyncClient(timeout=90, follow_redirects=False) as client:
            return await client.post(models.ENDPOINT, json=body,
                headers={"Authorization": "Bearer " + self.api_key.get_secret_value()})

    def _preflight(self):
        if offline() or self.model not in panel():
            raise LLMError("Pilot blocked by offline mode or model allowlist")

    async def generate_content_async(self, llm_request, stream=False):
        self._preflight()
        route = self.route
        body = dict(model=self.model, messages=models.messages_for(llm_request),
                    tools=models.tools_for(llm_request), max_tokens=MAX_OUTPUT,
                    provider={"only": [route["tag"]], "allow_fallbacks": False,
                              "require_parameters": True,
                              "max_price": {"prompt": float(route["prompt"]),
                                            "completion": float(route["completion"]), "request": 0}})
        self.ledger.reserve(self.model, route)
        # No automatic retries. A lost response may already have been billed.
        response = await self._request(body)
        if response.status_code == 404:
            self.ledger.record(event="settle", cost="0", rejected=404, model=self.model, provider=route["provider"])
            self.ledger.pending = None
            raise LLMError("Route unavailable: " + response.json()["error"]["message"][:200])
        data = response.raise_for_status().json()
        self.ledger.settle(data)
        if data["usage"].get("is_byok") and not (self.allow_linked and self.model.startswith(("openai/", "google/"))):
            raise LLMError("Linked provider billing detected. Stop and review.")
        if data["model"] != self.model or data["provider"] != route["provider"]:
            raise LLMError("Unexpected model or provider. Review the ledger.")
        choice = data["choices"][0]
        if choice.get("error"):
            raise LLMError("Provider returned an incomplete generation")
        yield models.response_for(choice["message"], data["usage"], data["model"], choice.get("finish_reason"))


def execute(routes, key, remaining, allow_linked=False):
    cfg = runner.load_config(ROOT / "config.toml", "title-study")
    cfg["session"].update(base_seed=70000, seeds=3, max_output_tokens=MAX_OUTPUT)
    cfg.update(models=[{"id": mid} for mid in routes], routes=routes, budget={"max_usd": 2})
    snapshot = RUN / "run_config.json"
    ledger = Ledger(RUN / "requests.jsonl", remaining)
    if snapshot.exists():
        if json.loads(snapshot.read_text()) != cfg:
            raise LLMError("Pilot settings or routes changed. Review before resuming.")
    else:
        snapshot.write_text(json.dumps(cfg, indent=2))
    catalog = runner.build_catalog(cfg["session"].get("catalog_salt", "v1"))
    ids = list(routes)
    for seed in range(3):
        for mid in ids[seed:] + ids[:seed]:
            if runner.session_paths(RUN, mid, seed)["summary"].exists():
                continue
            client = PilotModel(model=mid, api_key=key, route=routes[mid], ledger=ledger, allow_linked=allow_linked)
            result = runner.run_one(cfg=cfg, run_dir=RUN, catalog=catalog, model={"id": mid, "_provider": "openrouter"},
                                    seed_idx=seed, client=client, price=None, budget=None, verbose=False)
            if result["end_reason"] in ("api_error", "budget", "interrupted"):
                raise LLMError("Pilot stopped. Inspect the incomplete session and ledger.")
    print(f"Completed 36 sessions. Reported total USD {ledger.total}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-paid-pilot", action="store_true",
                        help="Allow only the fixed 36-session pilot up to $2 total")
    parser.add_argument("--allow-linked-billing", action="store_true",
                        help="Count linked provider costs alongside OpenRouter charges within $2")
    args = parser.parse_args()
    routes = discover()
    if not args.authorize_paid_pilot:
        print("Catalog check only. No inference requests.")
        return
    key = runner.load_api_key("OPENROUTER_PILOT_KEY")
    if not key:
        raise LLMError("Set OPENROUTER_PILOT_KEY in the root .env")
    result = httpx.get(f"{API}/key", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    remaining = check_key(result.raise_for_status().json()["data"])
    RUN.mkdir(parents=True, exist_ok=True)
    lock = RUN / ".pilot.lock"
    with lock.open("x"):
        try:
            execute(routes, key, remaining, allow_linked=args.allow_linked_billing)
        finally:
            lock.unlink()


if __name__ == "__main__":
    main()
