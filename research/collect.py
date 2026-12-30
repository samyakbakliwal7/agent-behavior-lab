"""Launch the approved schedule using a private, local funding record and the frozen runner."""
import argparse
import contextlib
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path

from agent_behavior_lab import runner, study
from agent_behavior_lab.llm import offline
from research import audit, preflight, rate_limit, study_key, verify_packet

OPS = study.ROOT / "runs/osf-submission"
RUN = study.ROOT / "runs/matched-study-v1"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def settings(record):
    if (not record.get("registration", "").startswith("https://osf.io/")
            or record.get("archive_sha256") != verify_packet.ARCHIVE_SHA256
            or record.get("approved_combined_usd") != "12"
            or record.get("include_byok") is not True
            or record.get("schedule") != "matched-study-v1"):
        raise ValueError("Missing or unsuitable local authorization")
    return record["registration"], Decimal(record["approved_combined_usd"])


def checked_access(cfg, resume):
    """Validate a live resume against its exact saved routes, including the GLM tie."""
    if offline() or not study.REGISTRATION or study.APPROVED_LIMIT != study_key.MAX_LIMIT:
        raise RuntimeError("Missing live authorization")
    if cfg != study.plan(True) or (resume and cfg != json.loads((RUN / "run_config.json").read_bytes())):
        raise RuntimeError("Study snapshot changed")
    routes = cfg["routes"] if resume else None
    ties = preflight.catalog_check(resume_routes=routes)
    if not ties:
        return study.live_access(cfg)
    # The archived live_access repeats pilot discovery, which ranks equally priced tags
    # alphabetically. Repeat the full catalog check against the registered Wafer route
    # instead, with the same key checks and an additional BYOK check on both reads.
    if not resume or ties != ["z-ai/glm-5.3-flash"]:
        raise RuntimeError("Unreviewed provider ranking change")
    key = runner.load_api_key("OPENROUTER_STUDY_KEY")
    cap, remaining = study_key.check_key()
    if not key or cap != study.APPROVED_LIMIT or preflight.catalog_check(resume_routes=routes) != ties:
        raise RuntimeError("Unstable route or key during resume")
    if key != runner.load_api_key("OPENROUTER_STUDY_KEY"):
        raise RuntimeError("Study key changed during resume")
    print(stamp(), "Verified GLM on registered wafer/us twice. No provider substitution.", flush=True)
    return key, remaining


def collect(resume):
    if offline():
        raise RuntimeError("Offline mode prevents live collection")
    record = json.loads((OPS / "approved-run.json").read_text())
    registration, limit = settings(record)
    if (RUN / "run_config.json").exists() != resume:
        raise RuntimeError("Check run directory and resume mode before proceeding")
    verify_packet.verify()
    # Operational parameters only. Keep the archived source, design and scoring unchanged.
    study.REGISTRATION, study.APPROVED_LIMIT = registration, limit
    cfg = study.plan(True)
    key, remaining = checked_access(cfg, resume)
    cap, verified = study_key.check_key()
    if cap != limit or verified != remaining or (not resume and verified != limit):
        raise RuntimeError("Unexpected study-key limit or usage. Review before launch")
    print(stamp(), "Preflight passed. Starting fixed schedule of", len(cfg["schedule"]), "sessions.", flush=True)
    while True:
        try:
            study.execute(RUN, cfg, key, remaining)
            break
        except study.LLMError as exc:
            if rate_limit.REJECTED not in str(exc) and not str(exc).startswith("Unresolved charge."):
                raise
            rate_limit.reconcile(RUN, cfg, key)
            # The frozen runner skips saved sessions and allows at most two attempts per seed.
            verify_packet.verify()
            key, remaining = checked_access(cfg, True)
            if study_key.check_key() != (limit, remaining):
                raise RuntimeError("Key usage changed during recovery")
            print(stamp(), "Resuming the registered schedule.", flush=True)
    # Never compute or display treatment effects during collection.
    result = audit.audit(RUN)
    study.write_json(OPS / "completion-audit.json", {"at": stamp(), **result})
    print(stamp(), "Completeness audit passed.", result["sessions"], "sessions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--resume", action="store_true", help="Only after reviewing an interrupted attempt")
    args = parser.parse_args()
    os.umask(0o077)
    with (OPS / "collection.log").open("a", buffering=1) as log, contextlib.redirect_stdout(log):
        print(stamp(), "Preflight starting", "PID", os.getpid(), "resume", args.resume)
        try:
            collect(args.resume)
        except BaseException as exc:
            # Do not dump request headers, provider response text or outcome data.
            print(stamp(), "Paused.", type(exc).__name__, "Inspect the blinded run status and ledger before retrying.")
            raise SystemExit(1) from None
