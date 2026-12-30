"""Verify schedule, shared feed, completeness and billing without estimating effects."""
import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from agent_behavior_lab import pilot, runner, study
from agent_behavior_lab.levers import LeverAssigner
from research.schedule import schedule


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(directory):
    cfg = json.loads((directory / "run_config.json").read_text())
    status = json.loads((directory / "status.json").read_text())
    mock = cfg["study_mode"] == "synthetic"
    prefix = "mock/" if mock else ""
    jobs = [(seed, prefix + name) for seed, name in schedule()]
    check(jobs == list(map(tuple, cfg["schedule"])), "Schedule drift")
    check(status["processed"] == len(jobs), "Run still in progress")
    missing = set(map(tuple, status["missing_after_retry"]))
    check(missing <= set(jobs), "Unexpected missing job")
    totals = Counter()
    expected = Counter()
    labels = Counter()
    feed = {}
    for seed, name in jobs:
        idx = seed - cfg["session"]["base_seed"]
        paths = runner.session_paths(directory, name, idx)
        attempt = directory / "attempts" / paths["summary"].stem
        failures = [i for i in (1,2) if (attempt / str(i) / "failed.json").exists()]
        if (seed, name) in missing:
            check(failures == [1,2], "Unverified failure")
            continue
        check(failures in ([], [1]), "Invalid retry history")
        study.verify_job(paths, name, seed)
        summary = json.loads(paths["summary"].read_text())
        check(summary["seed_idx"] == idx, "Wrong session index")
        check((summary["integration"] == "RehearsalModel") == mock, "Wrong agent type")
        totals[name] += 1
        expected[seed, name, len(failures)+1] = summary["steps"]
        assigner = LeverAssigner(seed, ["title_ai", "title_human"], .8)
        position = 0
        for line in paths["events"].read_text().splitlines():
            e = json.loads(line)
            if e["action"] != "impression" or e["source"] != "feed":
                continue
            label = assigner.draw()
            check(e["lever_draw"] == e["lever"] == label, "Wrong treatment")
            labels[label or "original"] += 1
            v = e["video_id"]
            check(feed.setdefault((seed, position), v) == v, "Feed order mismatch")
            position += 1
    check(totals == status["completed"], "Completion counts differ")
    for suffix in ("summary.json", "transcript.json", "events.jsonl"):
        check(len(list((directory / "sessions").glob("*." + suffix))) == sum(totals.values()),
              "Unexpected file count")
    path = directory / "requests.jsonl"
    ledger = pilot.Ledger(path, Decimal(0), limit=Decimal(cfg["budget"]["max_usd"]))
    check(ledger.total == Decimal(status["ledger_usd"]) <= ledger.limit, "Ledger total mismatch")
    calls = Counter()
    seen = []
    current = None
    with path.open() as lines:
        for line in lines:
            r = json.loads(line)
            job = (r["seed"], prefix + r["model"], r["attempt"])
            check(r["synthetic"] == mock, "Mixed billing modes")
            route = cfg["routes"][r["model"]]
            if r["event"] == "reserve":
                check(r["route"] == route, "Route changed")
                current = job
                if not seen or seen[-1] != job[:2]:
                    seen.append(job[:2])
            else:
                check(current == job and r["provider"] == route["provider"], "Billing identity mismatch")
                calls[job] += 1
    check(seen == jobs, "Execution order differs from plan")
    check(all(calls[j] == n for j,n in expected.items()), "Turn count mismatch")
    return {"mode": cfg["study_mode"], "sessions": sum(totals.values()), "models": len(totals),
            "missing": len(missing), "requests": sum(calls.values()), "feed_impressions": dict(labels),
            "ledger_usd": str(ledger.total), "inconclusive": status["inconclusive"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
