"""Radar version 2. Three equal parts: value on NORMAL profit, momentum, improving accounts.

  python scripts/radar_v2.py --scan       score today's stocks (fetches fresh Screener pages)
  python scripts/radar_v2.py --backtest   one check on past years from cached data (no earnings surprise)

Version 1's scripts, rules and results are never changed by this file.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, statistics as st, sys, time
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

import data_sources as ds
from common import CACHE_DIR, IST, ROOT, load_rules, today_ist
from radar import RADAR_RULES, listed_years, vintage_rows
from radar_features import MONTHS, _year, annual_index, features_at
from radar_prices import latest_price, load_prices, median_traded, price_at

RULES = ROOT / "rules" / "radar_v2_rules.yaml"
LOCK = ROOT / "rules" / "radar_v2_lock.json"
OUT = ROOT / "docs" / "data" / "v2"
PAGES = CACHE_DIR / "v2_pages.json.gz"
LENDERS = ("financial services", "bank", "finance", "insurance", "nbfc", "capital markets")
ok = lambda x: x is not None and not (isinstance(x, float) and math.isnan(x))


def shift(ym, n):
    y, m = map(int, ym.split("-")); t = y * 12 + m - 1 + n
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def rules():
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


def fingerprint():
    return hashlib.sha1(RULES.read_bytes() + (ROOT / "scripts" / "radar_v2.py").read_bytes()).hexdigest()[:10]


def is_lender(rec):
    s = (rec.get("industry") or "").lower()
    return bool(rec.get("fin_layout")) or any(w in s for w in LENDERS)


def accounts(rec, i, min_years, max_years):
    """Everything taken from the yearly accounts up to column i. None if there is too little data."""
    pl, bs, cf = rec["pl"], rec.get("bs") or {}, rec.get("cf") or {}
    L = pl["labels"]
    get = lambda k, j: pl[k][j] if j >= 0 and j < len(pl.get(k) or []) and ok(pl[k][j]) else None
    B = {k: {a: b for a, b in zip(bs.get("labels") or [], bs.get(k) or []) if ok(b)} for k in
         ("equity_capital", "reserves", "borrowings", "total_assets", "other_assets", "other_liabilities")}
    C = {a: b for a, b in zip(cf.get("labels") or [], cf.get("cfo") or []) if ok(b)}

    def equity(j):
        a, b = (B[k].get(L[j]) if j >= 0 else None for k in ("equity_capital", "reserves"))
        return a + b if ok(a) and ok(b) else None

    def div(a, b):
        return a / b if ok(a) and ok(b) and b > 0 else None
    np0, sales, eq = get("net_profit", i), get("sales", i), equity(i)
    if not (ok(np0) and ok(sales) and sales > 0 and ok(eq) and eq > 0) or i < min_years - 1:
        return None
    span = range(max(0, i - max_years + 1), i + 1)
    margins = [m for j in span if ok(m := div(get("net_profit", j), get("sales", j)))]
    roes = [r for j in span if ok(r := div(get("net_profit", j), equity(j)))]
    if len(margins) < min_years or len(roes) < min_years:
        return None
    normal = min(np0, sales * st.mean(margins), eq * st.mean(roes))
    cfo3 = [C.get(L[j]) for j in range(i - 2, i + 1)]
    if not all(ok(c) for c in cfo3):
        return None

    # F-score: nine yes/no tests, this year against last year
    TA = lambda j: B["total_assets"].get(L[j]) if j >= 0 else None
    roa = [div(get("net_profit", j), TA(j)) for j in (i - 1, i)]
    lev = [div(B["borrowings"].get(L[j], 0), TA(j)) for j in (i - 1, i)]
    # Screener has no current ratio: other assets / other liabilities is the closest available stand-in
    liq = [div(B["other_assets"].get(L[j]), B["other_liabilities"].get(L[j])) for j in (i - 1, i)]
    turn = [div(get("sales", j), TA(j)) for j in (i - 1, i)]
    opm = [get("opm", j) for j in (i - 1, i)]
    cap = [B["equity_capital"].get(L[j]) for j in (i - 1, i)]
    shares = [div(get("net_profit", j), get("eps", j)) for j in (i - 1, i)]
    up = lambda p: p[1] > p[0] if ok(p[0]) and ok(p[1]) else None
    grew = [p[1] / p[0] - 1 for p in (cap, shares) if ok(p[0]) and ok(p[1]) and p[0] > 0]
    tests = {"Profitable": np0 > 0, "Cash from operations": cfo3[-1] > 0, "Return on assets up": up(roa),
             "Cash exceeds profit": cfo3[-1] > np0, "Debt share not up": lev[1] <= lev[0] if ok(lev[0]) and ok(lev[1]) else None,
             "Short-term cover up (approx.)": up(liq), "No new shares": min(grew) <= .02 if grew else None,
             "Margin up": up(opm), "Sales per asset up": up(turn)}
    known = [v for v in tests.values() if v is not None]
    if len(known) < 7:
        return None
    cap3 = B["equity_capital"].get(L[i - 3])
    return {"fy": L[i], "np": np0, "normal": normal, "margin": margins[-1] * 100, "margin_avg": st.mean(margins) * 100,
            "margin_sd": st.stdev(margins) * 100, "book": eq, "cfo3": sum(cfo3), "de": B["borrowings"].get(L[i], 0) / eq,
            "fscore": sum(known), "ftests": {k: v for k, v in tests.items()},
            "dilution3": (B["equity_capital"].get(L[i], 0) / cap3 - 1) * 100 if ok(cap3) and cap3 > 0 else None}


def momentum(ser, ym):
    p = lambda k: price_at(ser, shift(ym, -k), back=1)
    p0, p1, p6, p12 = p(0), p(1), p(6), p(12)
    m = [ser.get(shift(ym, -k)) for k in range(13)]
    rets = [m[k] / m[k + 1] - 1 for k in range(12) if ok(m[k]) and ok(m[k + 1])]
    if not (p0 and p1 and p6 and p12) or len(rets) < 9:
        return None
    vol = st.stdev(rets)
    return {"mom6": (p0 / p6 - 1) * 100, "mom12_1": (p1 / p12 - 1) * 100,
            "mom6_adj": (p0 / p6 - 1) / vol, "mom12_adj": (p1 / p12 - 1) / vol} if vol > 0 else None


def excluded(a, pledge, r):
    x = r["exclude"]
    if a["de"] > x["max_de"]: return f"debt is {a['de']:.1f}x equity"
    if ok(pledge) and pledge > x["max_pledge"]: return f"{pledge:.0f}% of promoter shares pledged"
    if a["cfo3"] < 0: return "negative operating cash flow over 3 years"
    if a["fscore"] < x["min_fscore"]: return f"F-score of only {a['fscore']}"
    return None


def score(df, r):
    """Percentile ranks among the stocks given; three groups weigh the same."""
    d = df.copy()
    k = lambda c: d[c].astype(float).rank(pct=True).fillna(.5)
    d["value"] = (k("normal_yield") + k("cfo_yield") + k("book_yield")) / 3
    d["momentum"] = (k("mom6_adj") + k("mom12_adj")) / 2
    d["improve"] = (k("fscore") + k("surprise")) / 2
    d["peak"] = d["margin"] > d["margin_avg"] + r["normal_profit"]["peak_sd"] * d["margin_sd"]
    d.loc[d["peak"], "improve"] = d.loc[d["peak"], "improve"].clip(upper=.5)
    d["score"] = (d["value"] + d["momentum"] + d["improve"]) / 3 * 100
    return d.sort_values("score", ascending=False)


def row(a, mom, mcap, surprise):
    return {**a, **mom, "mcap": mcap, "surprise": surprise, "normal_yield": a["normal"] / mcap * 100,
            "cfo_yield": a["cfo3"] / 3 / mcap * 100, "book_yield": a["book"] / mcap * 100}


# ---------------------------------------------------------------- live scan
def parse_quarters(html):
    from bs4 import BeautifulSoup
    h, rows = ds.parse_table(BeautifulSoup(html, "lxml").find(id="quarters"))
    return {"labels": h, "net_profit": ds.pick(rows, "Net Profit") or []}


def surprise_of(q, mcap, today):
    """Latest quarter's profit minus the same quarter last year, as % of market value."""
    v = {(_year(l), MONTHS.get(l[:3])): p for l, p in zip(q["labels"], q["net_profit"]) if ok(p) and _year(l)}
    if not v: return None, None
    y, m = max(v)
    if (today.year - y) * 12 + today.month - m > 6 or (y - 1, m) not in v: return None, None
    return (v[(y, m)] - v[(y - 1, m)]) / mcap * 100, f"{[k for k, n in MONTHS.items() if n == m][0]} {y}"


def fetch_page(sym, session):
    for path in (f"/company/{sym}/consolidated/", f"/company/{sym}/"):
        g = ds._get(session, "https://www.screener.in" + path)
        if g is not None and g.ok and (rec := ds.parse_screener_html(g.text, sym)):
            return {"rec": rec, "q": parse_quarters(g.text)}
    return None


def held_symbols():
    f = OUT / "portfolio.json"
    return set(json.loads(f.read_text())["holdings"]) if f.exists() else set()


def scan(budget_min):
    r, date, now = rules(), today_ist(), datetime.now(IST)
    u = r["universe"]
    cache, P = ds.load_cache(), load_prices()
    pages = json.loads(gzip.open(PAGES, "rt").read()) if PAGES.exists() else {}
    held = held_symbols()
    todo, live = [], max((max(s) for s in P["series"].values() if s), default=None)
    for sym, rec in cache.items():
        ser = P["series"].get(sym)
        if "pl" not in rec or not ser: continue
        traded = median_traded((P.get("traded") or {}).get(sym), shift(max(ser), 1))
        liquid = ok(traded) and traded >= u["min_monthly_traded_cr"] and max(ser) >= shift(live, -1)
        # a slightly wider size net, because cached market values can be two weeks old
        if sym in held or (liquid and ok(rec.get("mcap")) and u["min_mcap_cr"] * .7 <= rec["mcap"] <= u["max_mcap_cr"] * 1.3
                           and not (u["exclude_lenders"] and is_lender(rec))):
            todo.append(sym)
    fresh = lambda s: s in pages and (now - datetime.fromisoformat(pages[s]["rec"]["fetched_at"])).days < 7
    need = [s for s in todo if not fresh(s)]
    print(f"{len(cache)} cached, {len(todo)} to score, {len(need)} pages to fetch")
    session, wait, end, bad = ds.make_session(), load_rules()["data"]["throttle_seconds"], time.time() + budget_min * 60, 0
    for n, sym in enumerate(sorted(need, key=lambda s: s not in held), 1):
        if time.time() > end: print("Time budget used up"); break
        p = fetch_page(sym, session)
        if p: pages[sym] = p
        else: bad += 1
        if n % 100 == 0: print(f"  {n}/{len(need)} fetched, {bad} failed", flush=True)
        time.sleep(wait)
    pages = {s: p for s, p in pages.items() if s in todo}
    PAGES.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(PAGES, "wt") as f: json.dump(pages, f)

    rows, out, why = [], {}, {}
    for sym in todo:
        if not fresh(sym): why["no fresh page"] = why.get("no fresh page", 0) + 1; continue
        rec, q = pages[sym]["rec"], pages[sym]["q"]
        mcap, ser = rec.get("mcap"), P["series"][sym]
        a = accounts(rec, len(rec["pl"]["labels"]) - 1, u["min_years"], r["normal_profit"]["years"])
        mom = momentum(ser, max(ser))
        reason = None
        if not a or not mom or not ok(mcap): reason = "not enough data"
        elif not u["min_mcap_cr"] <= mcap <= u["max_mcap_cr"]: reason = "outside the size range"
        elif u["exclude_lenders"] and is_lender(rec): reason = "bank or lender"
        elif a["np"] <= 0: reason = "loss last year"
        elif (listed_years(rec) or 0) < u["min_years"]: reason = "listed under 5 years"
        hard = excluded(a, rec.get("pledge_pct"), r) if a else None
        if hard: out[sym] = hard
        if (reason or hard) and not (sym in held and a and mom and ok(mcap) and not hard):
            k = reason or "hard exclusion"; why[k] = why.get(k, 0) + 1; continue
        sur, sq = surprise_of(q, mcap, now)
        dd = [x for x in (rec.get("debtor_hist") or {}).get("values") or [] if ok(x)]
        ph = [x for x in (rec.get("promoter_hist") or {}).get("values") or [] if ok(x)]
        rows.append({"symbol": sym, "name": rec["name"], "industry": (rec.get("industry") or "Unknown").split(" / ")[-1],
                     "price": rec.get("price"), "pe": rec.get("pe"), "roce": rec.get("roce_top"), "roe": rec.get("roe_top"),
                     "pledge": rec.get("pledge_pct"), "quarter": sq, "new_buy": reason is None,
                     "promoter_chg": round(ph[-1] - ph[-2], 2) if len(ph) > 1 else None,
                     "debtor_jump": len(dd) > 3 and dd[-1] - dd[-4] > r["flags"]["max_debtor_rise3"], **row(a, mom, mcap, sur)})
    if len(rows) < 200:
        print(f"Only {len(rows)} stocks scored ({why}); keeping the previous list"); return 1
    d = score(pd.DataFrame(rows), r)
    d["rank"] = d["new_buy"].cumsum()                 # rank among stocks that could be bought today
    d.loc[~d["new_buy"], "rank"] += 1
    d["heavy_dilution"] = d["dilution3"].fillna(0) > r["flags"]["max_dilution3"]
    OUT.mkdir(parents=True, exist_ok=True)
    keep = d[(d["rank"] <= 100) | d["symbol"].isin(held)]
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else None
    res = {"date": date, "fingerprint": fingerprint(), "locked": bool(lock and lock["fingerprint"] == fingerprint()),
           "lock": lock, "scored": int(d["new_buy"].sum()), "left_out": why, "surprise_known": int(d["surprise"].notna().sum()),
           "excluded_held": {s: out[s] for s in held if s in out}, "peak_share": round(float(d["peak"].mean()) * 100, 1),
           "eligible": sorted(d.loc[d["new_buy"], "symbol"]), "stocks": json.loads(keep.round(3).to_json(orient="records"))}
    (OUT / "latest.json").write_text(json.dumps(res, separators=(",", ":")))
    print(f"Scored {res['scored']}; surprise known for {res['surprise_known']}; left out {why}")
    print("Top 10:", ", ".join(d.loc[d["new_buy"], "symbol"].head(10)))
    return 0


# ---------------------------------------------------------------- what to buy and sell
def review_due(last, today, r):
    """True if a review day has passed since the last review (always true before the first)."""
    if not last: return True
    return any(last < f"{y}-{d}" <= today for y in (int(last[:4]), int(today[:4])) for d in r["portfolio"]["reviews"])


def decide(state, latest, r):
    """Sell on a hard exclusion or a fall below the sell rank. Missing data never triggers a sale."""
    p, by = r["portfolio"], {s["symbol"]: s for s in latest["stocks"]}
    held, sells, notes = state["holdings"], {}, {}
    scored_well = {s["symbol"] for s in latest["stocks"] if s["rank"] <= p["sell_below_rank"]}
    known_out = set(latest["excluded_held"]) | {s for s in held if s in by}
    for s in held:
        if s in latest["excluded_held"]: sells[s] = latest["excluded_held"][s]
        elif s in by and s not in scored_well: sells[s] = f"rank fell to {by[s]['rank']}"
        elif s not in known_out: notes[s] = "no fresh data, so kept"
    stay = [s for s in held if s not in sells]
    count = {}
    for s in stay: count[held[s]["industry"]] = count.get(held[s]["industry"], 0) + 1
    buys = []
    for s in latest["stocks"]:
        if len(stay) + len(buys) >= p["holdings"]: break
        if s["new_buy"] and s["symbol"] not in held and s["rank"] <= p["sell_below_rank"] and count.get(s["industry"], 0) < p["max_per_industry"]:
            buys.append(s["symbol"]); count[s["industry"]] = count.get(s["industry"], 0) + 1
    return {"date": latest["date"], "sells": sells, "buys": buys, "notes": notes}


# ---------------------------------------------------------------- one check on the past
def backtest():
    r, v1 = rules(), yaml.safe_load(RADAR_RULES.read_text())
    u, n, rng = r["universe"], r["portfolio"]["holdings"], np.random.default_rng(7)
    cache, P = ds.load_cache(), load_prices(); P.setdefault("traded", {})
    recs = {s: x for s, x in cache.items() if "pl" in x}
    picks1 = {p["vintage"]: p["picks"] for p in json.loads((ROOT / "docs/data/latest.json").read_text())["backtest"]["past_picks"]}
    res = []
    for y in range(2019, 2024):                       # 2017-18 lack five years of accounts
        base = vintage_rows(recs, P, y, v1, set()).set_index("symbol")
        rows = []
        for sym, f in base.iterrows():
            rec = recs[sym]
            if u["exclude_lenders"] and is_lender(rec): continue
            a = accounts(rec, annual_index(rec, y), u["min_years"], r["normal_profit"]["years"])
            mom = momentum(P["series"][sym], f"{y}-06")
            if a and mom and not excluded(a, None, r): rows.append({"symbol": sym, "industry": (rec.get("industry") or "Unknown").split(" / ")[-1],
                                                                    **row(a, mom, f["_mcap"], None)})
        d = score(pd.DataFrame(rows), r)
        top, seen = [], {}
        for s, ind in zip(d["symbol"], d["industry"]):
            if seen.get(ind, 0) < r["portfolio"]["max_per_industry"] and len(top) < n: top.append(s); seen[ind] = seen.get(ind, 0) + 1
        out = {"year": y, "universe": len(base), "scored": len(d)}
        for key, col in (("y3", "ret"), ("now", "ret_to_now")):
            v = base[col].to_numpy(float); mine = base.loc[top, col]
            rand = np.array([v[rng.choice(len(v), n, replace=False)].mean() for _ in range(5000)])
            out[key] = {"v2": round(float(mine.mean()), 3), "average": round(float(v.mean()), 3), "median": round(float(np.median(v)), 3),
                        "v1_top15": round(float(np.mean([p[col] for p in picks1[y]])), 3), "beats_random": round(float((rand < mine.mean()).mean()) * 100, 1),
                        "v2_ex_best3": round(float(mine.sort_values()[:-3].mean()), 3), "below_cost": int((mine < 1).sum())}
        out["picks"] = [[s, base.at[s, "name"], round(base.at[s, "ret"], 2), round(base.at[s, "ret_to_now"], 2)] for s in top]
        res.append(out)
        print("BT", json.dumps({k: v for k, v in out.items() if k != "picks"}))
        print("   ", ", ".join(f"{p[0]} {p[2]}x/{p[3]}x" for p in out["picks"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "backtest.json").write_text(json.dumps({"run": today_ist(), "fingerprint": fingerprint(), "years": res}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true"); ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--budget-min", type=float, default=150)
    a = ap.parse_args()
    sys.exit(backtest() if a.backtest else scan(a.budget_min) if a.scan else 0)
