"""Reconcile only confirmed, unbilled HTTP 429s. Leave the registered attempt limit to study.run_job."""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
import fcntl
import hashlib
import json
import os
import time

import httpx
from agent_behavior_lab import pilot, runner, study
from agent_behavior_lab.llm import offline
from research import study_key
from research.audit import check

REJECTED = "HTTPStatusError: Client error '429 Too Many Requests' for url 'https://openrouter.ai/api/v1/chat/completions'"


def compare(rows, data):
    """Validate every preceding reservation and match the dedicated key down to nanodollars."""
    cap, remaining = study_key.validate(data)
    check(cap == study_key.MAX_LIMIT and len(rows) % 2 == 1, "Unexpected cap or ledger length")
    router = linked = Decimal(0)
    for start, end in zip(rows[::2], rows[1::2]):
        check(start["event"] == "reserve" and end["event"] == "settle" and not start["synthetic"]
              and not end["synthetic"] and start["route"]["provider"] == end["provider"]
              and all(start[k] == end[k] for k in ("seed", "model", "attempt")), "Ledger identity mismatch")
        cost = Decimal(end["cost"])
        total = pilot.billable(end)
        check(0 <= cost <= total == Decimal(end["combined_cost"]) <= Decimal(start["amount"]),
              "Invalid settlement")
        router += cost.quantize(Decimal("1e-9"), rounding=ROUND_DOWN)
        linked += total - cost
    check(router == Decimal(str(data["usage"])) and linked == Decimal(str(data["byok_usage"])),
          "Provider totals differ. Review billing.")
    # Binary arithmetic depends on whether the service adds charges before
    # subtraction. Allow only exact representations of these calculations.
    # Neither the component checks above nor the ledger use these floats.
    c, r, b = float(cap), float(router), float(linked)
    balances = {cap - router - linked}
    balances.update(Decimal(str(x)) for x in (c - (r + b), c - r - b, c - b - r))
    check(remaining in balances, "Provider balance differs. Review billing.")
    return {"router_usage": str(router), "byok_usage": str(linked), "remaining": str(remaining)}


def reconcile(run, cfg, key):
    check(not offline() and key and cfg["study_mode"] == "live", "Live study key required")
    with (run / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(json.loads((run / "run_config.json").read_bytes()) == cfg, "Snapshot drift")
        path = run / "requests.jsonl"
        raw = path.read_bytes()
        check(raw.endswith(b"\n"), "Truncated ledger")
        rows = [json.loads(line) for line in raw.splitlines()]
        last = rows[-1]
        seed, model, attempt = (last[k] for k in ("seed", "model", "attempt"))
        check(last["event"] == "reserve" and not last["synthetic"] and attempt in (1, 2)
              and [seed, model] in cfg["schedule"] and last["route"] == cfg["routes"][model],
              "No matching open reservation")
        idx = seed - cfg["session"]["base_seed"]
        final = runner.session_paths(run, model, idx)["summary"]
        stage = run / "attempts" / final.stem / str(attempt)
        marker = stage / "failed.json"
        check(not final.exists() and not marker.exists() and
              (stage.parent / "1/failed.json").exists() == (attempt == 2), "Attempt conflict")
        partial = runner.session_paths(stage, model, idx)["summary"].with_suffix(".incomplete.json")
        info = json.loads(partial.read_bytes())
        check(info["model"] == model and info["seed"] == seed and info["end_reason"] == "api_error"
              and (info.get("error") or "").splitlines()[:1] == [REJECTED], "Not a confirmed HTTP 429")
        prior = sum(1 for e in rows if e["event"] == "settle"
                    and all(e[k] == last[k] for k in ("model", "seed", "attempt")))
        check(prior == info["steps"], "Unexpected call count")
        # Allow the account to catch up before a read-only key check. Never retry the individual call.
        delay = max(0, partial.stat().st_mtime + 120 - time.time())
        if delay:
            print(f"HTTP 429. Waiting {delay:.0f}s before checking billing.", flush=True)
            time.sleep(delay)
        response = httpx.get("https://openrouter.ai/api/v1/key", timeout=20, follow_redirects=False,
                             headers={"Authorization": "Bearer " + key})
        usage = compare(rows, response.raise_for_status().json()["data"])
        check(path.read_bytes() == raw, "Ledger changed during reconciliation")
        at = datetime.now(timezone.utc).isoformat()
        evidence = dict(at=at, model=model, seed=seed, attempt=attempt, reason="HTTP 429, no additional charge",
                        prior_sha256=hashlib.sha256(raw).hexdigest(), prior_length=len(raw), **usage)
        study.write_json(stage / "reconciliation.json", evidence)
        correction = dict(event="settle", model=model, provider=last["route"]["provider"], seed=seed,
                          attempt=attempt, synthetic=False, cost="0", combined_cost="0", rejected=429,
                          reconciled_at=at)
        with path.open("a") as output:
            print(json.dumps(correction), file=output, flush=True)
            os.fsync(output.fileno())
        study.write_json(marker, evidence)
        print(at, "Reconciled HTTP 429", model, seed, "failed attempt", attempt, flush=True)
