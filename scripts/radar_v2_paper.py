"""Paper portfolio for radar version 2: Rs 10 lakh, 25 stocks, costs included, never a real order.

  python scripts/radar_v2_paper.py             fill queued trades and update values
  python scripts/radar_v2_paper.py --review    also queue trades if a quarterly review is due (after a scan)
  python scripts/radar_v2_paper.py --control   compare with 5,000 random baskets (needs the monthly price cache)
"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timedelta

import numpy as np

import radar_v2 as v2
from common import today_ist
from paper import nse_closes, yahoo_ticker

PORT, BENCH = v2.OUT / "portfolio.json", {"Nifty Smallcap 250": "NIFTYSMLCAP250.NS", "Nifty 50": "^NSEI"}


def new_state(r):
    return {"capital": r["portfolio"]["capital"], "cash": r["portfolio"]["capital"], "costs": 0.0, "holdings": {}, "orders": None,
            "started": None, "last_date": None, "last_review": None, "bench": {}, "history": [], "trades": [], "notes": {}, "universe": []}


def fetch(symbols, start):
    """{symbol: {date: (close, split, dividend)}}; benchmarks are keyed by name."""
    import yfinance as yf
    t = {yahoo_ticker(s): s for s in symbols} | {b: n for n, b in BENCH.items()}
    out, todo = {}, sorted(t)
    for threads in (True, False):
        if not todo: break
        raw = yf.download(todo, start=start, auto_adjust=False, actions=True, group_by="ticker", progress=False, threads=threads)
        for k in todo:
            if k in raw.columns.get_level_values(0):
                d = raw[k].dropna(subset=["Close"])
                if len(d): out[t[k]] = {i.strftime("%Y-%m-%d"): (float(x["Close"]), float(x.get("Stock Splits") or 0), float(x.get("Dividends") or 0)) for i, x in d.iterrows()}
        todo = [k for k in todo if t[k] not in out]
    lost = [t[k] for k in todo if t[k] in symbols and not t[k].isdigit()]
    if lost:
        for s, d in nse_closes(lost, start).items():
            if d: out[s] = {k: (c, 0.0, 0.0) for k, c in d.items()}
    print("Prices:", len(out), "missing:", [t[k] for k in todo if t[k] not in out] or "none")
    return out


def fill(s, px, day, r, info):
    p, h, o = r["portfolio"], s["holdings"], s["orders"]
    c, trade = p["cost_per_side"], lambda side, sym, q, x, why: s["trades"].append(
        {"date": day, "side": side, "symbol": sym, "name": h[sym]["name"], "qty": q, "price": round(x, 2), "why": why})

    def sell(sym, q, why):
        x = px[sym][day][0]; s["cash"] += q * x * (1 - c); s["costs"] += q * x * c; trade("SELL", sym, q, x, why); h[sym]["qty"] -= q
    for sym, why in list(o["sells"].items()):
        if sym in h and day in px.get(sym, {}): sell(sym, h[sym]["qty"], why); del h[sym]; del o["sells"][sym]
        elif sym not in h: del o["sells"][sym]
    total = s["cash"] + sum(x["qty"] * x["last"] for x in h.values())
    for sym, x in h.items():
        if day in px.get(sym, {}) and x["qty"] * px[sym][day][0] > p["trim_above"] * total and not o.get("trimmed"):
            q = int(x["qty"] - p["trim_above"] * total / px[sym][day][0])
            if q > 0: sell(sym, q, "above 15% of the portfolio")
    o["trimmed"] = True
    if not o["sells"]:                                    # buy only once every sale has gone through
        buys = [b for b in o["buys"] if day in px.get(b, {})]
        if buys: each = min(total / p["holdings"], s["cash"] / len(o["buys"]))
        for sym in buys:
            x = px[sym][day][0]; q = int(each / (x * (1 + c)))
            o["buys"].remove(sym)
            if q < 1: continue
            i = info.get(sym, {})
            h[sym] = {"name": i.get("name", sym), "industry": i.get("industry", "Unknown"), "qty": q, "cost": x * (1 + c), "last": x, "bought_on": day}
            s["cash"] -= q * x * (1 + c); s["costs"] += q * x * c; trade("BUY", sym, q, x, f"rank {i.get('rank', '-')}")
    if not o["sells"] and not o["buys"]: s["orders"] = None
    elif (datetime.fromisoformat(day) - datetime.fromisoformat(o["date"])).days > 14:
        s["notes"] |= {x: "could not be traded within two weeks" for x in [*o["sells"], *o["buys"]]}; s["orders"] = None


def update(s, px, r, info):
    ref = px.get("Nifty 50") or {}
    after = s["last_date"] or (s["orders"] or {}).get("date")
    if not after: return
    for day in sorted(d for d in ref if d > after):
        for sym, x in s["holdings"].items():
            if day in px.get(sym, {}):
                close, split, div = px[sym][day]
                if split > 0: x["qty"] = int(round(x["qty"] * split, 6)); x["cost"] /= split; x["last"] /= split
                s["cash"] += x["qty"] * div
        if s["orders"] and day > s["orders"]["date"]: fill(s, px, day, r, info)
        for sym, x in s["holdings"].items():
            if day in px.get(sym, {}): x["last"] = px[sym][day][0]
        if not s["holdings"]: continue
        s["started"] = s["started"] or day
        row = {"date": day, "v2": round(s["cash"] + sum(x["qty"] * x["last"] for x in s["holdings"].values()), 2)}
        for n in BENCH:
            if day in px.get(n, {}):
                b = s["bench"].setdefault(n, {"value": s["capital"], "date": day})
                prev = px[n].get(b["date"])
                if prev: b.update(value=b["value"] * px[n][day][0] / prev[0], date=day)
            if n in s["bench"]: row[n] = round(s["bench"][n]["value"], 2)
        s["history"].append(row); s["last_date"] = day


def control(s, r):
    """Random 25-stock baskets from the list frozen at the start, bought at the first month-end and never changed."""
    if not s["started"]: return
    P, m0 = v2.load_prices()["series"], s["started"][:7]
    end = max(max(x) for x in P.values() if x)
    base = [h for h in s["history"] if h["date"][:7] == m0]
    out = {"from": m0, "to": end, "ready": end > m0}
    if out["ready"]:
        ret = np.array([v2.price_at(P[u], end, back=24) / P[u][m0] for u in s["universe"] if P.get(u) and P[u].get(m0)])
        mine = [h["v2"] for h in s["history"] if h["date"][:7] <= end][-1] / base[-1]["v2"]
        rng = np.random.default_rng(7); n = r["portfolio"]["holdings"]
        rand = np.array([ret[rng.choice(len(ret), n, replace=False)].mean() for _ in range(5000)])
        out |= {"stocks": len(ret), "v2": round(mine, 4), "average": round(float(ret.mean()), 4), "median_basket": round(float(np.median(rand)), 4),
                "beats": round(float((rand < mine).mean()) * 100, 1)}
    (v2.OUT / "control.json").write_text(json.dumps(out)); print("Control", out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--review", action="store_true"); ap.add_argument("--control", action="store_true")
    a, r = ap.parse_args(), v2.rules()
    latest = json.loads((v2.OUT / "latest.json").read_text())
    s = json.loads(PORT.read_text()) if PORT.exists() else new_state(r)
    info = {x["symbol"]: x for x in latest["stocks"]}
    syms = set(s["holdings"]) | set((s["orders"] or {}).get("buys", []))
    if s["orders"] or s["holdings"]:
        start = s["last_date"] or s["orders"]["date"]
        update(s, fetch(syms, (datetime.fromisoformat(start) - timedelta(days=7)).strftime("%Y-%m-%d")), r, info)
    if a.review and not s["orders"] and latest["date"] == today_ist() and v2.review_due(s["last_review"], latest["date"], r):
        o = v2.decide(s, latest, r)
        if not s["universe"]:
            s["universe"] = latest["eligible"]
            v2.LOCK.write_text(json.dumps({"fingerprint": latest["fingerprint"], "frozen_on": latest["date"]}, indent=1))
        s.update(last_review=latest["date"], notes=o["notes"], orders=o if o["buys"] or o["sells"] else None)
        print("Queued:", len(o["sells"]), "sales,", len(o["buys"]), "purchases")
    if a.control: control(s, r)
    PORT.write_text(json.dumps(s, separators=(",", ":")))
    print("Value", s["history"][-1] if s["history"] else "not started")


if __name__ == "__main__":
    sys.exit(main())
