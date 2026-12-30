"""Execute the matched-title schedule. Rehearsals never load credentials or use HTTP."""
import argparse
import fcntl
import hashlib
import json
import os
import time
import zlib
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from research.schedule import schedule
from . import pilot, runner
from .llm import LLMError, MockClient, offline
from .planted import PlantedAgent

ROOT = runner.ROOT
# No funding or registration has been approved for confirmatory collection.
APPROVED_LIMIT = None
REGISTRATION = None
REHEARSAL_LIMIT = Decimal("30")  # synthetic USD only
SUCCESS = {"time_up", "closed_app", "max_steps", "stopped_responding"}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def fingerprint():
    files = [*sorted((ROOT / "agent_behavior_lab").glob("*.py")), ROOT / "research/schedule.py",
             ROOT / "research/panel.csv", ROOT / "requirements.txt"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def plan(live):
    cfg = runner.load_config(ROOT / "config.toml", "matched-titles")
    routes = json.loads((ROOT / "research/study-routes.json").read_text())
    if set(routes) != set(pilot.panel()):
        raise LLMError("Route snapshot does not cover the panel")
    if cfg["session"]["max_output_tokens"] != pilot.MAX_OUTPUT:
        raise LLMError("Reservation and generation token caps disagree")
    jobs = list(schedule())
    if len(set(jobs)) != 1500 or len(jobs) != 1500:
        raise LLMError("Invalid study schedule")
    names = {m: m if live else "mock/" + m for m in routes}
    cfg.update(models=[{"id": name} for name in names.values()], routes=routes,
               planned_counts=dict(Counter(names[m] for _, m in jobs)),
               study_mode="live" if live else "synthetic", registration=REGISTRATION if live else None,
               budget={"max_usd": str(APPROVED_LIMIT if live else REHEARSAL_LIMIT)},
               schedule=[[seed, names[m]] for seed, m in jobs], code=fingerprint())
    return cfg


class RehearsalModel(pilot.PilotModel):
    """Replace only the transport. Exercise the real request, usage and ledger paths."""
    policy: Any

    def _preflight(self):
        if self.api_key.get_secret_value() or not offline():
            raise LLMError("Rehearsal requires offline mode and no credentials")

    async def _request(self, body):
        msg, _ = self.policy.chat("mock/random", body["messages"], body["tools"])
        inputs = len(json.dumps(body)) // 4
        outputs = len(json.dumps(msg)) // 4
        cost = (inputs * Decimal(self.route["prompt"]) +
                outputs * Decimal(self.route["completion"])) / 1_000_000
        linked = self.model.startswith(("openai/", "google/"))
        usage = dict(prompt_tokens=inputs, completion_tokens=outputs, is_byok=linked,
                     cost=0 if linked else float(cost),
                     cost_details={"upstream_inference_cost": float(cost)})
        return httpx.Response(200, request=httpx.Request("POST", "https://offline.invalid"),
                              json={"model": self.model, "provider": self.route["provider"],
                                    "usage": usage, "id": f"synthetic-{self.policy.n}",
                                    "choices": [{"message": msg}]})


def live_access(cfg):
    if not REGISTRATION or APPROVED_LIMIT is None or offline():
        raise LLMError("Main collection locked. Registration and a separate spending limit are required.")
    key = runner.load_api_key("OPENROUTER_STUDY_KEY")
    if not key:
        raise LLMError("Missing separate study key")
    response = httpx.get(f"{pilot.API}/key", headers={"Authorization": f"Bearer {key}"}, timeout=20)
    data = response.raise_for_status().json()["data"]
    remaining = Decimal(str(data["limit_remaining"]))
    if data.get("limit_reset") or not 0 < remaining <= Decimal(str(data["limit"])) <= APPROVED_LIMIT:
        raise LLMError("Study key must have an appropriate non-renewing cap")
    if pilot.discover() != cfg["routes"]:
        raise LLMError("Provider route or price drift. Pause before inference.")
    return key, remaining


def verify_job(paths, name, seed):
    summary = json.loads(paths["summary"].read_text())
    if (summary["model"], summary["seed"], summary["end_reason"] in SUCCESS) != (name, seed, True):
        raise LLMError("Invalid session summary")
    if len(json.loads(paths["transcript"].read_text())["turns"]) != summary["steps"]:
        raise LLMError("Incomplete transcript")
    counts = Counter()
    for line in paths["events"].read_text().splitlines():
        event = json.loads(line)
        if event["model"] != name or event["seed_idx"] != summary["seed_idx"]:
            raise LLMError("Mismatched event identity")
        counts[event["action"]] += 1
    if counts["watch"] != summary["watches"] or counts["impression"] != summary["impressions"]:
        raise LLMError("Incomplete event log")


def run_job(directory, cfg, catalog, ledger, key, seed, name):
    synthetic = cfg["study_mode"] == "synthetic"
    mid = name.removeprefix("mock/") if synthetic else name
    idx = seed - cfg["session"]["base_seed"]
    paths = runner.session_paths(directory, name, idx)
    if paths["summary"].exists():
        verify_job(paths, name, seed)
        return True
    attempts = directory / "attempts" / paths["summary"].stem
    for number in (1, 2):
        stage = attempts / str(number)
        saved = runner.session_paths(stage, name, idx)
        if (stage / "failed.json").exists():
            continue
        if not saved["summary"].exists():
            if stage.exists():
                raise LLMError(f"Interrupted attempt needs review: {stage}")
            stage.mkdir(parents=True)
            ledger.context = {"seed": seed, "attempt": number, "synthetic": synthetic}
            params = dict(model=mid, route=cfg["routes"][mid], ledger=ledger, api_key=key, allow_linked=True)
            if synthetic:
                rng_seed = zlib.crc32(f"{seed}/{mid}".encode())
                policy = MockClient(catalog, seed=rng_seed) if idx % 2 else PlantedAgent(seed=rng_seed)
                client = RehearsalModel(**params, policy=policy)
            else:
                client = pilot.PilotModel(**params)
            result = runner.run_one(cfg=cfg, run_dir=stage, catalog=catalog, model={
                "id": name, "_provider": "synthetic" if synthetic else "openrouter"},
                seed_idx=idx, client=client, price=None, budget=None, verbose=False, quiet=True)
            if result["end_reason"] not in SUCCESS:
                error = result.get("error") or result["end_reason"]
                # Only a reconciled provider generation error may be retried automatically.
                if ledger.pending is not None or error != "LLMError: Provider returned an incomplete generation":
                    raise LLMError(f"Paused at {stage}: {error}")
                write_json(stage / "failed.json", {"reason": error})
                continue
        # Summary is the commit marker. A crash during promotion can resume here.
        paths["summary"].parent.mkdir(exist_ok=True)
        for kind in ("events", "transcript", "summary"):
            if saved[kind].exists():
                saved[kind].replace(paths[kind])
        verify_job(paths, name, seed)
        return True
    return False


def execute(directory, cfg, key, remaining, stop_after=None):
    if cfg["study_mode"] != "synthetic" and (
        not REGISTRATION or APPROVED_LIMIT is None or not key or offline() or cfg != plan(True)
    ):
        raise LLMError("Live study is locked or differs from the approved plan")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = directory / "run_config.json"
        log = directory / "requests.jsonl"
        if snapshot.exists():
            if json.loads(snapshot.read_text()) != cfg or not log.exists():
                raise LLMError("Study snapshot changed or ledger missing")
        else:
            if any(p.name != ".study.lock" for p in directory.iterdir()):
                raise LLMError("Refusing to initialize a nonempty study directory")
            log.touch(exist_ok=False)
            write_json(snapshot, cfg)
        ledger = pilot.Ledger(log, remaining, limit=Decimal(cfg["budget"]["max_usd"]))
        catalog = runner.build_catalog(cfg["session"]["catalog_salt"])
        completed = Counter()
        missing = []
        start = time.monotonic()
        for i, (seed, name) in enumerate(cfg["schedule"], 1):
            if run_job(directory, cfg, catalog, ledger, key, seed, name):
                completed[name] += 1
            else:
                missing.append([seed, name])
            if i % 100 == 0 or i == stop_after or i == len(cfg["schedule"]):
                status = {"mode": cfg["study_mode"], "processed": i, "completed": dict(completed),
                          "missing_after_retry": missing, "ledger_usd": str(ledger.total),
                          "elapsed_this_invocation_s": round(time.monotonic()-start, 2)}
                write_json(directory / "status.json", status)
                print(f"{i} processed, {sum(completed.values())} complete, {ledger.total:.5f} ledger USD", flush=True)
            if i == stop_after:
                return
        if len(list((directory / "sessions").glob("*.summary.json"))) != sum(completed.values()):
            raise LLMError("Unexpected session files")
        status["inconclusive"] = [m for m, n in cfg["planned_counts"].items() if 20 * (n - completed[m]) > n]
        write_json(directory / "status.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Locked until separately approved")
    parser.add_argument("--stop-after", type=int, help="Rehearsal checkpoint for testing resume")
    args = parser.parse_args()
    if args.live and args.stop_after is not None:
        parser.error("Checkpoints are rehearsal-only")
    cfg = plan(args.live)
    if args.live:
        key, remaining = live_access(cfg)
    else:
        os.environ["AGENT_BEHAVIOR_OFFLINE"] = "1"
        key, remaining = "", REHEARSAL_LIMIT
        print("Synthetic rehearsal. All amounts are simulated. Actual spend is zero.")
    directory = ROOT / "runs" / ("matched-study-v1" if args.live else "matched-rehearsal-v2")
    execute(directory, cfg, key, remaining, args.stop_after)


if __name__ == "__main__":
    main()
