"""Pre-registration: freeze the picking rules and keep a test period nobody has looked at.

The *pick hash* fingerprints everything that decides which stocks are picked: the rules that
matter (backtest set-up, gates, quality checks, model) and the source code of the functions
that compute features and scores. Costs, run budgets and page text are left out.

rules/preregistration.json records each registration: date, pick hash, reason, and the
vintages whose outcomes had already been seen. Any vintage NOT in that list is the locked
holdout: the first run that can score it writes the result to docs/data/holdout.json and later
runs never overwrite it. If the rules change without re-registering, the page says so and
holdout results are marked as not clean.

  python scripts/prereg.py --register "reason"   # freeze the current rules
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from datetime import date

import yaml

from common import ROOT

REG = ROOT / "rules" / "preregistration.json"
HOLDOUT = ROOT / "docs" / "data" / "holdout.json"
RULES = ROOT / "rules" / "radar_rules.yaml"
PICK_KEYS = ("backtest", "gates", "quality", "model", "survivorship")


def _code() -> str:
    import radar
    import radar_features as rf
    import radar_prices as rp
    fns = [rf.features_at, rf.price_features, rf.annual_index, rf.dilution_factor, rp.price_at,
           rp.median_traded, radar.quality_ok, radar.soft_flags, radar.passes_gates, radar.mcap_then,
           radar.FactorModel, radar.score, radar.rank_features, radar.add_labels]
    return "\n".join(inspect.getsource(f) for f in fns)


def pick_hash(rr: dict) -> str:
    sub = {k: rr.get(k) for k in PICK_KEYS}
    sub["backtest"] = {k: v for k, v in (sub["backtest"] or {}).items() if k not in ("vintages",)}
    blob = json.dumps(sub, sort_keys=True, default=str) + _code()
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def vintages(rr: dict, today: date | None = None) -> list[int]:
    """Every 1-July decision year from vintages_from whose outcome is already known."""
    bt, today = rr["backtest"], today or date.today()
    h = bt["horizon_years"]
    last = today.year - h - (0 if (today.month, today.day) >= (7, 1) else 1)
    return list(range(int(bt.get("vintages_from", min(bt.get("vintages", [2017])))), last + 1))


def load() -> dict:
    return json.loads(REG.read_text()) if REG.exists() else {"registrations": []}


def current(reg: dict | None = None) -> dict | None:
    reg = reg or load()
    return reg["registrations"][-1] if reg["registrations"] else None


def status(rr: dict, today: date | None = None) -> dict:
    reg = load()
    cur, h = current(reg), pick_hash(rr)
    seen = set(cur["seen_vintages"]) if cur else set()
    return {"registered": bool(cur), "frozen": bool(cur) and cur["pick_hash"] == h, "pick_hash": h,
            "registered_hash": cur and cur["pick_hash"], "registered_on": cur and cur["date"],
            "seen_vintages": sorted(seen), "holdout_vintages": [v for v in vintages(rr, today) if v not in seen],
            "next_holdout": max(seen | {0}) + 1 if seen else None,
            "history": [{k: r[k] for k in ("date", "pick_hash", "reason")} for r in reg["registrations"]]}


def lock_holdout(results: list[dict], st: dict, date_str: str) -> dict:
    """Write each holdout vintage's result once; never overwrite."""
    hold = json.loads(HOLDOUT.read_text()) if HOLDOUT.exists() else {"vintages": {}}
    for e in results:
        v = str(e["vintage"])
        if int(v) in st["holdout_vintages"] and v not in hold["vintages"]:
            hold["vintages"][v] = {**e, "revealed_on": date_str, "pick_hash": st["pick_hash"],
                                   "clean": st["frozen"]}
    HOLDOUT.parent.mkdir(parents=True, exist_ok=True)
    HOLDOUT.write_text(json.dumps(hold, indent=1, default=float))
    return hold


def register(reason: str, today: date | None = None) -> dict:
    rr = yaml.safe_load(RULES.read_text())
    reg = load()
    today = today or date.today()
    entry = {"date": today.isoformat(), "pick_hash": pick_hash(rr), "reason": reason,
             # everything whose outcome is known today has been seen, so it can't be a holdout
             "seen_vintages": vintages(rr, today)}
    reg["registrations"].append(entry)
    REG.write_text(json.dumps(reg, indent=1))
    return entry


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", metavar="REASON", required=True)
    print(json.dumps(register(ap.parse_args().register), indent=1))
