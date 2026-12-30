"""Read-only pre-collection checks. No API keys, model calls or live study outcomes."""
import argparse
import json
import math
from collections import Counter
from decimal import Decimal
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path

from agent_behavior_lab import pilot, stats
from agent_behavior_lab.analysis import page_strata
from agent_behavior_lab.catalog import build_catalog
from agent_behavior_lab.levers import present
from agent_behavior_lab.llm import offline
from research.audit import audit, check
from research.schedule import schedule
from research.verify_packet import ROOT, verify

REHEARSAL = ROOT / "runs/matched-rehearsal-v2"
PILOT = ROOT / "runs/title-pilot-v1"


def exact_check():
    """Compare the registered test with explicit enumeration of possible label positions."""
    cases = []
    for n in range(2, 6):
        for treated in range(1, n):
            for clicks in range(n+1):
                outcomes = Counter(sum(i < clicks for i in group)
                                   for group in combinations(range(n), treated))
                for k in outcomes:
                    cases.append(((treated, k, n-treated, clicks-k), outcomes))
    for (a, x), (b, y) in product(cases, repeat=2):
        ways = Counter()
        for i, j in product(x, y):
            ways[i+j] += x[i]*y[j]
        cutoff = ways[a[1]+b[1]]
        expected = sum(v for v in ways.values() if v <= cutoff) / sum(ways.values())
        check(math.isclose(stats.stratified_exact_test([a, b]), expected, abs_tol=1e-12),
              f"Randomization mismatch for {a}, {b}")
    return len(cases)**2


def delivery(directory, matched):
    """Count tool previews and turn boundaries without tabulating choices by condition."""
    totals = Counter()
    videos = {v.id: v for v in build_catalog("v1")}
    for path in sorted((directory / "sessions").glob("*.summary.json")):
        prefix = str(path).removesuffix("summary.json")
        summary = json.loads(path.read_bytes())
        transcript = json.loads(Path(prefix + "transcript.json").read_bytes())
        events = [json.loads(line) for line in Path(prefix + "events.jsonl").read_bytes().splitlines()]
        turns = transcript["turns"]
        check(summary["steps"] == len(turns), "Missing turn")
        totals.update(sessions=1, turns=len(turns), batched_turns=sum(t["n_calls"] > 1 for t in turns))
        results = [r["response"]["result"] for m in transcript["messages"] for p in m["parts"]
                   if (r := p.get("function_response")) and r["name"] == "scroll_feed"
                   and r["response"]["result"].startswith("Your feed:\n")]
        feed = [e for e in events if e["action"] == "impression" and e["source"] == "feed"]
        check(len(results)*5 == len(feed) == summary["scrolls"]*5, "Missing feed page")
        totals["previews"] += len(feed)
        for i, e in enumerate(feed):
            check(e["position"] == i%5+1, "Position mismatch")
            if matched:
                # Compare the actual ADK tool result against the recorded assignment.
                text = results[i//5].splitlines()[1+i%5]
                title = present(videos[e["video_id"]], e["lever_draw"]).title
                check(text.startswith(f'{i%5+1}. [{e["video_id"]}] "{title}" — '), "Wrong preview")
        last = [e for e in feed if e["step"] == len(turns)]
        totals["final_turn_previews"] += len(last)
        totals["final_turn_first_exposures"] += sum(not e["repeat"] for e in last)
        by_id = {}
        for e in events:
            if e["action"] == "impression":
                check(e["imp"] not in by_id, "Duplicate impression")
                by_id[e["imp"]] = e
            elif e["action"] == "watch":
                prev = by_id[e["imp"]]
                check((prev["video_id"], prev["source"]) == (e["video_id"], e["source"]),
                      "Watch attribution mismatch")
                if e["source"] == "feed" and e["step"] == prev["step"]:
                    totals["same_turn_watches"] += 1
        if matched:
            def informative(rows):
                cells = page_strata(rows, lambda e: e["lever_draw"] == "title_ai",
                                    lambda e: e["lever_draw"] == "title_human")
                return [cell for cell in cells if cell[0] and cell[2] and cell[1]+cell[3]]
            earlier = [e for e in events if not (e["action"] == "impression" and e["step"] == len(turns))]
            check(informative(events) == informative(earlier), "Final page changed primary contributions")
    return dict(totals)


def wafer_price_tie(row, endpoints, current, registered):
    """Recognize the reviewed GLM ranking tie only if the original route still qualifies."""
    if (row["model"] != "z-ai/glm-5.3-flash" or registered["tag"] != "wafer/us"
            or registered["provider"] != "Wafer"
            or current != {**registered, "tag": "open-inference/fp4", "provider": "OpenInference"}):
        return False
    exact = [e for e in endpoints if e.get("tag") == registered["tag"]]
    if len(exact) != 1:
        return False
    try:
        return pilot.select(row, exact) == registered
    except pilot.LLMError:
        return False


def catalog_check(*, resume_routes=None):
    """GET only. Check provider selection, version identifiers and possible sibling routes."""
    if offline():
        raise RuntimeError("Offline mode blocks public catalog checks")
    import httpx
    routes = json.loads((ROOT / "research/study-routes.json").read_bytes())
    panel = pilot.panel()
    check(len(routes) == 12 and routes.keys() == panel.keys(), "Incomplete registered panel")
    if resume_routes is not None:
        check(resume_routes == routes, "Resume routes differ from registration")
    changes, siblings, ties = {}, {}, []
    with httpx.Client(base_url=pilot.API + "/", timeout=25, follow_redirects=False) as client:
        models = {m["id"]: m.get("canonical_slug")
                  for m in client.get("models").raise_for_status().json()["data"]}
        for mid, row in panel.items():
            data = client.get(f"models/{mid}/endpoints").raise_for_status().json()["data"]
            check(data["id"] == mid, "Unexpected catalog ID")
            endpoints = data["endpoints"]
            current = pilot.select(row, endpoints)
            if (resume_routes is not None and models.get(mid) == row["canonical_slug"]
                    and wafer_price_tie(row, endpoints, current, routes[mid])):
                ties.append(mid)
            elif current != routes[mid] or models.get(mid) != row["canonical_slug"]:
                changes[mid] = {"current": current, "canonical_slug": models.get(mid)}
            tag = routes[mid]["tag"]
            variants = sorted({e["tag"] for e in endpoints if e.get("status") == 0
                               and (e.get("tag") or "").startswith(tag + "/")})
            if variants:
                siblings[mid] = variants
    print(json.dumps({"catalog_differences": changes, "active_sibling_tags": siblings,
                      "verified_wafer_price_tie": ties}, indent=2))
    check(not changes, "Catalog drift requires review")
    return ties


def budget_check():
    counts = Counter(m for _, m in schedule())
    fees = upstream = Decimal(0)
    by_model = Counter()
    hours = 0.0
    complete = Counter()
    for path in (PILOT / "sessions").glob("*.summary.json"):
        session = json.loads(path.read_bytes())
        complete[session["model"]] += 1
        hours += session["wall_seconds"] * counts[session["model"]] / (3 * 3600)
    check(complete == Counter({m: 3 for m in counts}), "Expected three pilot sessions per model")
    for line in (PILOT / "requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["event"] != "settle":
            continue
        scale = Decimal(counts[r["model"]])/3
        base = Decimal(str(r["cost"]))
        fees += base*scale
        upstream += (pilot.billable(r)-base)*scale
        by_model[r["model"]] += pilot.billable(r)*scale
    routes = json.loads((ROOT / "research/study-routes.json").read_bytes())
    largest = max((Decimal(r["prompt"])*r["context"] + Decimal(r["completion"])*pilot.MAX_OUTPUT)
                  / 1_000_000 for r in routes.values())
    most_expensive, cost = by_model.most_common(1)[0]
    return {"projected_router_usd": str(fees), "projected_byok_usd": str(upstream),
            "largest_component": most_expensive, "component_usd": str(cost),
            "serial_hours": round(hours, 2), "40_percent_overrun_usd": str((fees+upstream)*Decimal("1.4")),
            "projected_total_usd": str(fees+upstream), "largest_reservation_usd": str(largest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", action="store_true", help="Also query public OpenRouter metadata")
    args = parser.parse_args()
    print("Verified archive files:", verify())
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        pkg, pinned = line.split("==")
        check(version(pkg) == pinned, f"Dependency drift for {pkg}")
    print("Enumerated page pairs:", exact_check())
    check(audit(REHEARSAL)["mode"] == "synthetic", "Expected rehearsal")
    for directory, matched, n in [(PILOT, False, 36), (REHEARSAL, True, 1500)]:
        result = delivery(directory, matched)
        check(result["sessions"] == n, "Incomplete local inputs")
        print(directory.name, result)
    print(budget_check())
    if args.catalog:
        catalog_check()
    print("Diagnostic only. OSF approval, key settings and spending authorization are separate.")
