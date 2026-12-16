"""Multibagger Radar - deep scan every 15 days.

  python scripts/radar.py --demo            # offline, synthetic data
  python scripts/radar.py --limit 300       # quick real run
  python scripts/radar.py                   # full run (hours: refreshes every stock)

Biases and how this handles them
  look-ahead      only annual results for years ending by 31 March are used at a 1 July date
  real-time test  walk-forward: each test year is scored by a model trained only on years
                  whose outcome was already known by then (vintage + horizon <= test year)
  survivorship    delisted / suspended BSE companies are added to the history; a company
                  that stops trading before the outcome date counts as a miss unless its last
                  price had already reached the target
  dilution        past market cap = today's cap x price change / share-count growth since
  tradability     liquidity gate on median monthly traded value before each date
  hindsight       every run's list is frozen in a forward ledger with a hash of the rules,
                  and tracked against the market from then on
Writes docs/data/latest.json, docs/data/stocks/*.json and docs/data/ledger.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from common import DISCLAIMER, IST, ROOT, load_rules, setup_logging, today_ist
from radar_features import FEATURES, dilution_factor, features_at
from radar_prices import last_month, latest_price, median_traded, price_at

RADAR_RULES = ROOT / "rules" / "radar_rules.yaml"
OUT_DIR = ROOT / "docs" / "data"
STOCK_DIR = OUT_DIR / "stocks"
LEDGER = OUT_DIR / "ledger.json"


def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _shift(ym, months):
    y, m = map(int, ym.split("-"))
    m += months
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return f"{y:04d}-{m:02d}"


def mcap_then(rec, year, p_then, p_now):
    """Market cap at a past date, corrected for shares issued since."""
    mcap_now = rec.get("mcap")
    if _ok(p_then) and _ok(p_now) and p_now > 0 and _ok(mcap_now):
        return mcap_now * p_then / p_now / dilution_factor(rec, year)
    # delisted companies often have no current market cap: shares then x price then
    from radar_features import annual_index
    i = annual_index(rec, year)
    pl = rec.get("pl") or {}
    try:
        npf, eps = pl["net_profit"][i], pl["eps"][i]
    except (KeyError, IndexError, TypeError):
        return None
    if _ok(npf) and _ok(eps) and eps > 0 and npf > 0 and _ok(p_then):
        return npf / eps * p_then
    return None


def passes_gates(f, g, traded_cr) -> bool:
    if not f or not _ok(f.get("_mcap")):
        return False
    if not (g["min_mcap_cr"] <= f["_mcap"] <= g["max_mcap_cr"]):
        return False
    if f["_years"] < g["min_years_history"]:
        return False
    if g["require_profit"] and not (_ok(f["_np"]) and f["_np"] > 0):
        return False
    if _ok(f.get("de")) and f["de"] > g["max_de"]:
        return False
    if g.get("min_monthly_traded_cr") and not (_ok(traded_cr) and traded_cr >= g["min_monthly_traded_cr"]):
        return False
    return True


def quality_ok(f, q) -> bool:
    """A candidate must already be a decent business. Missing core numbers fail."""
    def need(k, lo=None, hi=None):
        v = f.get(k)
        if not _ok(v):
            return False
        return (lo is None or v >= lo) and (hi is None or v <= hi)

    def if_known(k, lo=None, hi=None):
        v = f.get(k)
        return not _ok(v) or ((lo is None or v >= lo) and (hi is None or v <= hi))

    return (need("roce", q["min_roce"]) and need("roe", q["min_roe"])
            and need("sales_cagr3", q["min_sales_cagr3"]) and need("pat_cagr3", q["min_pat_cagr3"])
            and need("cfo_pat3", q["min_cfo_pat3"]) and if_known("de", hi=q["max_de"])
            and if_known("debtor_days", hi=q.get("max_debtor_days"))
            and if_known("debtor_chg3", hi=q.get("max_debtor_rise3"))
            and ("promoter" in q.get("soft", []) or if_known("promoter", q["min_promoter"]))
            and ("dilution3" in q.get("soft", []) or if_known("dilution3", hi=q["max_dilution3"])))


def soft_flags(f, q) -> int:
    """Soft checks: count of warnings (low promoter stake, heavy dilution) - a penalty, not a veto."""
    n = 0
    for k in q.get("soft", []):
        v = f.get(k)
        if k == "promoter" and _ok(v) and v < q["min_promoter"]:
            n += 1
        if k == "dilution3" and _ok(v) and v > q["max_dilution3"]:
            n += 1
    return n


# ---------------------------------------------------------------- datasets
def vintage_rows(records, P, year, rr, delisted):
    bt, g = rr["backtest"], rr["gates"]
    t0, t_end = f"{year}-06", f"{year + bt['horizon_years']}-06"
    rows = []
    for sym, rec in records.items():
        ser = P["series"].get(sym)
        p0 = price_at(ser, t0, back=1)
        if not _ok(p0):
            continue
        pnow, _ = latest_price(ser)
        f = features_at(rec, year, mcap_then(rec, year, p0, pnow), p0, price_at(ser, f"{year - 1}-06"),
                        series=ser, ym=t0)
        if not passes_gates(f, g, median_traded(P["traded"].get(sym), t0)):
            continue
        p_end = price_at(ser, t_end, back=2)
        ended_early = False
        if not _ok(p_end):
            lm = last_month(ser)
            if lm and lm < t_end:          # stopped trading before the outcome date
                p_end, ended_early = ser[lm], True
            else:
                continue                    # outcome not known yet
        ret = p_end / p0
        f.update({"symbol": sym, "name": rec.get("name", sym), "vintage": year, "ret": ret,
                  "quality": quality_ok(f, rr["quality"]),
                  "soft_flags": soft_flags(f, rr["quality"]), "ended_early": ended_early,
                  "delisted": sym in delisted, "ret_to_now": (pnow / p0) if _ok(pnow) else None})
        rows.append(f)
    return pd.DataFrame(rows)


def listed_years(rec) -> int | None:
    """Years of public shareholding data: a listing-age proxy (pre-IPO P&L years don't count)."""
    ph = rec.get("promoter_hist")
    if ph is None:
        return None
    return sum(1 for v in (ph.get("values") or []) if _ok(v))


def live_rows(records, P, rr, delisted):
    lf = rr.get("live_filters", {})
    rows = []
    for sym, rec in records.items():
        if sym in delisted:
            continue
        ser = P["series"].get(sym)
        pnow, ym = latest_price(ser)
        if not ym:
            continue
        f = features_at(rec, None, rec.get("mcap"), pnow, price_at(ser, _shift(ym, -12)), series=ser, ym=ym)
        if not passes_gates(f, rr["gates"], median_traded(P["traded"].get(sym), _shift(ym, 1))):
            continue
        if not quality_ok(f, rr["quality"]):
            continue
        pledge = rec.get("pledge_pct")
        if _ok(pledge) and pledge > lf.get("max_pledge", 100):
            continue
        ly = listed_years(rec)
        f["listed_years"] = ly
        f["young"] = ly is None or ly < lf.get("min_listed_years", 0)
        f.update({"symbol": sym, "name": rec.get("name", sym), "industry": rec.get("industry", ""),
                  "price": rec.get("price") or pnow, "fy": f["_label"], "soft_flags": soft_flags(f, rr["quality"])})
        rows.append(f)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model
def rank_features(df, cols):
    """Percentile rank within each date (0..1); missing -> 0.5 (neutral)."""
    out = df.copy()
    grp = out["vintage"] if "vintage" in out else pd.Series(0, index=out.index)
    for c in cols:
        out[c + "_r"] = out.groupby(grp)[c].rank(pct=True).fillna(0.5)
    return out


def add_labels(hist, bt):
    """Multibagger label. relative: beat the median stock of the same window by
    relative_multiple and rise at least absolute_floor - a crash-recovery year then
    can't make every beaten-down stock a winner."""
    hist = hist.copy()
    med = hist.groupby("vintage")["ret"].transform("median")
    hist["market_median"] = med
    if bt.get("label_mode", "absolute") == "relative":
        hist["label"] = ((hist["ret"] >= med * bt["relative_multiple"])
                         & (hist["ret"] >= bt["absolute_floor"])).astype(int)
    else:
        hist["label"] = (hist["ret"] >= bt["target_multiple"]).astype(int)
    return hist


class SignedModel:
    """Score = weighted average of traits, each only in its sensible direction.
    Weights = prior (equal) blended with each trait's past edge; a trait whose edge ran
    the wrong way in the training years gets no learned weight."""

    def __init__(self, weights, signs, cols):
        self.cols = cols
        self.coef_ = np.array([[weights[c] * signs[c] for c in cols]])
        self.weights = weights


class FactorModel:
    """Fixed, equal-weight factor groups - nothing learned, so nothing to overfit.
    Score = average of the group scores (each group = average of its traits' percentile
    ranks in their stated direction), minus a penalty per soft flag."""

    def __init__(self, groups, signs, cols, penalty):
        self.cols, self.penalty, self.groups = cols, penalty, {}
        w = {c: 0.0 for c in cols}
        live = {g: [c for c in cs if c in cols] for g, cs in groups.items()}
        live = {g: cs for g, cs in live.items() if cs}
        for g, cs in live.items():
            for c in cs:
                w[c] += 1 / len(live) / len(cs)
                self.groups[c] = g
        self.weights = w
        self.coef_ = np.array([[w[c] * signs.get(c, 1) for c in cols]])


def trait_edge(df, c, sign=1):
    """Average over years of: hit rate in best fifth minus hit rate in worst fifth
    (by the trait in its stated direction), as a share of that year's base rate."""
    out = []
    for _, d in df.groupby("vintage"):
        base = d["label"].mean()
        if not base:
            continue
        r = d[c + "_r"] if sign > 0 else 1 - d[c + "_r"]
        known = d[c].notna()
        top, bot = d[known & (r >= 0.8)], d[known & (r <= 0.2)]
        if len(top) < 5 or len(bot) < 5:
            continue
        out.append((top["label"].mean() - bot["label"].mean()) / base)
    return float(np.mean(out)) if out else 0.0


def fit(train, cols, rr):
    m = rr["model"]
    if m.get("mode") == "logistic":
        from sklearn.linear_model import LogisticRegression
        X = train[[c + "_r" for c in cols]].values - 0.5
        lr = LogisticRegression(C=m["regularisation_C"], class_weight="balanced", max_iter=2000)
        lr.fit(X, train["label"].values)
        return lr
    signs = {c: m["directions"].get(c, 1) for c in cols}
    if m.get("mode") == "factor":
        return FactorModel(m["groups"], signs, cols, m.get("soft_flag_penalty", 0.05))
    learned = {c: max(0.0, trait_edge(train, c, signs[c])) for c in cols}
    # only traits that worked in the training years take part; the prior spreads evenly over them
    useful = [c for c in cols if learned[c] > 0] or cols
    tot = sum(learned[c] for c in useful)
    p = m.get("prior_share", 0.5)
    w = {c: 0.0 for c in cols}
    for c in useful:
        w[c] = p / len(useful) + ((1 - p) * learned[c] / tot if tot else (1 - p) / len(useful))
    return SignedModel(w, signs, cols)


def score(m, df, cols):
    X = df[[c + "_r" for c in cols]].values - 0.5
    if isinstance(m, FactorModel):
        flags = df["soft_flags"].fillna(0).values if "soft_flags" in df else 0
        return X @ m.coef_[0] + 0.5 - m.penalty * flags
    if isinstance(m, SignedModel):
        return X @ m.coef_[0] + 0.5        # 0..1, 0.5 = average on every trait
    return m.predict_proba(X)[:, 1]


def diagnostics(hist, cols, rr):
    """Each trait on its own: does its stated direction pick more multibaggers?"""
    signs = rr["model"]["directions"]
    out = []
    for c in cols:
        per = {}
        for v, d in hist.groupby("vintage"):
            per[int(v)] = round(trait_edge(d, c, signs.get(c, 1)) * 100, 1)
        vals = list(per.values())
        out.append({"feature": c, "label": FEATURES[c][0] if signs.get(c, 1) > 0 else FEATURES[c][1],
                    "edge_avg": round(float(np.mean(vals)), 1) if vals else None,
                    "years_positive": int(sum(x > 0 for x in vals)), "years": len(vals), "by_year": per})
    return sorted(out, key=lambda x: -(x["edge_avg"] or -1e9))


def _cagr(x, years):
    return round((float(x) ** (1 / years) - 1) * 100, 1) if _ok(x) and x > 0 else None


def net_multiple(ret, costs):
    """What an investor keeps per rupee: round-trip costs, then tax on any gain."""
    if not costs or not _ok(ret):
        return ret
    r = ret * (1 - costs.get("round_trip_pct", 0) / 100)
    return 1 + (r - 1) * (1 - costs.get("ltcg_tax_pct", 0) / 100) if r > 1 else r


def evaluate_one(d, top_n, trained_on, years=3, costs=None):
    d = d.sort_values("score", ascending=False)
    top = d.head(top_n)
    base = d["label"].mean()
    rng = np.random.default_rng(int(d["vintage"].iloc[0]))
    boot = [d.sample(len(top), replace=False, random_state=int(rng.integers(1e9)))["label"].mean() for _ in range(500)]
    ew_top, ew_all = float(top["ret"].mean()), float(d["ret"].mean())
    extra = {"ew_ret_top": round(ew_top, 2), "ew_ret_quality": round(ew_all, 2),
             "cagr_top": _cagr(ew_top, years), "cagr_quality": _cagr(ew_all, years),
             "alpha_cagr": (round(_cagr(ew_top, years) - _cagr(ew_all, years), 1)
                            if _cagr(ew_top, years) is not None and _cagr(ew_all, years) is not None else None),
             "rank_ic": round(float(d["score"].rank().corr(d["ret"].rank())), 3),
             "cagr_top_net": _cagr(float(top["ret"].map(lambda r: net_multiple(r, costs)).mean()), years),
             "cagr_quality_net": _cagr(float(d["ret"].map(lambda r: net_multiple(r, costs)).mean()), years),
             # hit rate a random pick of the same size gets 90% of the time (5th..95th pct)
             "random_hit_lo": round(float(np.percentile(boot, 5)) * 100, 1),
             "random_hit_hi": round(float(np.percentile(boot, 95)) * 100, 1)}
    if extra["cagr_top_net"] is not None and extra["cagr_quality_net"] is not None:
        extra["alpha_cagr_net"] = round(extra["cagr_top_net"] - extra["cagr_quality_net"], 1)
    return {"vintage": int(d["vintage"].iloc[0]), "trained_on": trained_on, "stocks": int(len(d)),
            "delisted_in_set": int(d["delisted"].sum()), "ended_early": int(d["ended_early"].sum()),
            "base_rate": round(base * 100, 1), "top_hit_rate": round(top["label"].mean() * 100, 1),
            "top_hits": int(top["label"].sum()), "top_n": int(len(top)),
            "lift": round(top["label"].mean() / base, 2) if base else None,
            "median_ret_top": round(float(top["ret"].median()), 2), "median_ret_all": round(float(d["ret"].median()), 2),
            "multibaggers_total": int(d["label"].sum()),
            "blowup_top": round(float((top["ret"] < 0.5).mean()) * 100, 1),
            "blowup_quality": round(float((d["ret"] < 0.5).mean()) * 100, 1),
            "caught_share": round(top["label"].sum() / d["label"].sum() * 100, 1) if d["label"].sum() else None,
            **extra}


def walk_forward(hist, cols, rr):
    """Score each year with a model that only knew outcomes available at that time."""
    bt = rr["backtest"]
    h = bt["horizon_years"]
    results, past = [], []
    for y in sorted(hist["vintage"].unique()):
        known = sorted(v for v in hist["vintage"].unique() if v + h <= y)
        train = hist[hist["vintage"].isin(known)]
        if rr["model"].get("mode") != "factor":
            if len(known) < bt["min_train_vintages"]:
                continue
            if train["label"].sum() < 3 or train["label"].nunique() < 2:
                continue
        test = hist[hist["vintage"] == y].copy()
        test["score"] = score(fit(train, cols, rr), test, cols)
        results.append(evaluate_one(test, bt["top_n"], [int(v) for v in known] if rr["model"].get("mode") != "factor" else [],
                                    bt["horizon_years"], rr.get("costs")))
        top = test.sort_values("score", ascending=False).head(15)
        past.append({"vintage": int(y), "picks": [
            {"symbol": r.symbol, "name": r.name, "ret": round(r.ret, 2),
             "ret_to_now": round(r.ret_to_now, 2) if _ok(r.ret_to_now) else None,
             "hit": bool(r.label), "ended_early": bool(r.ended_early)} for r in top.itertuples()]})
    return results, past


def _describe(c, row):
    hi, lo = FEATURES[c]
    return hi if row[c + "_r"] >= 0.5 else lo


def reasons(row, coefs, cols, k=3):
    contrib = {c: coefs[c] * (row[c + "_r"] - 0.5) for c in cols}
    best = sorted(contrib, key=contrib.get, reverse=True)[:k]
    weak = sorted(contrib, key=contrib.get)[:2]
    return ([_describe(c, row) for c in best if contrib[c] > 0],
            [_describe(c, row) for c in weak if contrib[c] < 0])


# ---------------------------------------------------------------- forward ledger
def update_ledger(date, rules_hash, radar, P, log):
    led = json.loads(LEDGER.read_text()) if LEDGER.exists() else {"runs": []}
    led["runs"] = [r for r in led["runs"] if r["date"] != date]
    led["runs"].append({"date": date, "rules_hash": rules_hash,
                        "picks": [{"symbol": r["symbol"], "name": r["name"], "price": r["price"],
                                   "score": r["score"]} for r in radar]})
    led["runs"].sort(key=lambda r: r["date"])
    LEDGER.write_text(json.dumps(led, separators=(",", ":")))

    # how each earlier run's picks have done since, against the whole market's median stock
    summary = []
    for run in led["runs"]:
        ym = run["date"][:7]
        rets = []
        for p in run["picks"]:
            ser = P["series"].get(p["symbol"])
            then, now = price_at(ser, ym, back=1), latest_price(ser)[0]
            if _ok(then) and _ok(now) and then > 0:
                rets.append(now / then - 1)
        mkt = []
        for ser in P["series"].values():
            then, now = price_at(ser, ym, back=1), latest_price(ser)[0]
            if _ok(then) and _ok(now) and then > 0:
                mkt.append(now / then - 1)
        summary.append({"date": run["date"], "rules_hash": run["rules_hash"], "picks": len(run["picks"]),
                        "tracked": len(rets),
                        "median_ret": round(float(np.median(rets)) * 100, 1) if rets else None,
                        "share_up": round(float(np.mean([x > 0 for x in rets])) * 100) if rets else None,
                        "best": round(max(rets) * 100, 1) if rets else None,
                        "market_median": round(float(np.median(mkt)) * 100, 1) if mkt else None})
    log.info("Ledger: %d runs recorded", len(led["runs"]))
    return summary


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget-min", type=float, default=None)
    ap.add_argument("--no-fetch", action="store_true", help="use cached data only")
    ap.add_argument("--telegram", action="store_true", help="send the top 10 to Telegram")
    a = ap.parse_args(argv)
    date = today_ist()
    log = setup_logging(date, "screener")
    rules_text = RADAR_RULES.read_text(encoding="utf-8")
    rr = yaml.safe_load(rules_text)
    rules_hash = hashlib.sha1(rules_text.encode()).hexdigest()[:8]
    import prereg
    rr["backtest"]["vintages"] = prereg.vintages(rr)
    pre = prereg.status(rr)
    cfg = load_rules()
    t0 = time.time()
    log.info("=== Multibagger Radar %s (rules %s, pick hash %s, %s) ===", date, rules_hash, pre["pick_hash"],
             "matches pre-registration" if pre["frozen"] else "NOT the pre-registered rules")

    delisted = set()
    if a.demo:
        from radar_demo import demo_data
        records, P, delisted = demo_data()
    else:
        import data_sources as ds
        from radar_prices import fetch_prices, load_prices
        session = ds.make_session()
        uni = ds.fetch_universe(cfg, session)
        if a.limit:
            uni = uni.head(a.limit)
        dl = pd.DataFrame(columns=["symbol", "name", "exchange", "isin"])
        if rr["survivorship"]["include_delisted"]:
            dl = ds.fetch_bse_status_list(rr["survivorship"]["bse_status_lists"], session)
            dl = dl[~dl["isin"].isin(uni["isin"]) & ~dl["symbol"].isin(uni["symbol"])]
            if a.limit:
                dl = dl.head(max(a.limit // 4, 1))
        delisted = set(dl["symbol"])
        cache = ds.load_cache()
        if not a.no_fetch:
            budget = (a.budget_min or rr["run"]["fetch_budget_minutes"]) * 60
            share = rr["run"]["delisted_share_of_budget"] if len(dl) else 0
            cache = ds.refresh_fundamentals(uni, cache, cfg, max_fetch=-1, session=session,
                                            max_age_days=rr["run"]["refresh_older_than_days"],
                                            deadline=time.time() + budget * (1 - share))
            if len(dl):   # delisted pages rarely change: fetch once, keep for a year
                cache = ds.refresh_fundamentals(dl, cache, cfg, max_fetch=-1, session=session,
                                                max_age_days=365, deadline=time.time() + budget * share)
            ds.save_cache(cache)
        both = pd.concat([uni, dl[uni.columns.intersection(dl.columns)]], ignore_index=True)
        P = load_prices() if a.no_fetch else fetch_prices(both)
        P.setdefault("traded", {})
        records = {s: cache[s] for s in both["symbol"] if s in cache and "pl" in cache[s]}
    log.info("Records: %d (delisted/suspended %d) | price series: %d", len(records),
             len(delisted & set(records)), len(P["series"]))

    bt = rr["backtest"]
    cols = list(FEATURES)
    frames = [vintage_rows(records, P, y, rr, delisted) for y in bt["vintages"]]
    frames = [f for f in frames if len(f)]
    hist = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if hist.empty:
        log.error("Not enough history to backtest (%d rows)", len(hist))
        return 1
    hist = add_labels(hist, bt)                     # judged against ALL gated stocks of the year
    gated_rows = len(hist)
    base_all = (hist.groupby("vintage")["label"].mean() * 100).round(1).to_dict()
    blow_all = (hist.groupby("vintage")["ret"].apply(lambda r: (r < 0.5).mean()) * 100).round(1).to_dict()
    med_all = hist.groupby("vintage")["ret"].median().round(2).to_dict()
    ew_all = hist.groupby("vintage")["ret"].mean().to_dict()
    ew_all_net = hist.groupby("vintage")["ret"].apply(lambda r: r.map(lambda x: net_multiple(x, rr.get("costs"))).mean()).to_dict()
    hist = hist[hist["quality"]].reset_index(drop=True)
    log.info("Quality gate: %d of %d stock-years kept", len(hist), gated_rows)
    if hist.empty or hist["label"].sum() < 5:
        log.error("Too few stock-years after the quality gate (%d)", len(hist))
        return 1
    coverage = {c: float(hist[c].notna().mean()) for c in cols}
    cols = [c for c in cols if coverage[c] >= rr["model"]["min_feature_coverage"]]
    hist = rank_features(hist, cols)
    diag = diagnostics(hist, cols, rr)
    for d_ in diag:
        log.info("  trait %-12s edge %6s%%  (+ in %d/%d years)", d_["feature"], d_["edge_avg"],
                 d_["years_positive"], d_["years"])
    log.info("Backtest rows %d (delisted %d, stopped early %d), hits %d, features %d", len(hist),
             int(hist["delisted"].sum()), int(hist["ended_early"].sum()), int(hist["label"].sum()), len(cols))

    wf, past = walk_forward(hist, cols, rr)
    for e in wf:
        e["base_rate_all"] = base_all.get(e["vintage"])   # random pick from ALL gated stocks
        e["blowup_all"] = blow_all.get(e["vintage"])        # share that lost half or more
        e["median_ret_market"] = med_all.get(e["vintage"])
        e["cagr_market"] = _cagr(ew_all.get(e["vintage"]), bt["horizon_years"])
        e["cagr_market_net"] = _cagr(ew_all_net.get(e["vintage"]), bt["horizon_years"])
    compare = []
    if rr["model"].get("compare_with"):
        import copy
        alt = copy.deepcopy(rr)
        alt["model"]["mode"] = rr["model"]["compare_with"]
        wf_alt, _ = walk_forward(hist, cols, alt)
        compare = [{k: e[k] for k in ("vintage", "top_hit_rate", "lift", "cagr_top", "alpha_cagr", "rank_ic", "blowup_top")}
                   for e in wf_alt]
        log.info("Old learned model for comparison: %s", [(e["vintage"], e["lift"], e["alpha_cagr"]) for e in compare])
    for e in wf:
        log.info("  %d: CAGR top %s%% vs quality %s%% vs all %s%% | IC %s | hit %s%% (random %s-%s%%)", e["vintage"],
                 e["cagr_top"], e["cagr_quality"], e.get("cagr_market"), e["rank_ic"], e["top_hit_rate"],
                 e["random_hit_lo"], e["random_hit_hi"])
        log.info("  %d (trained on %s): hit top %.1f%% | quality %.1f%% | all %s%% || lost half: top %s%% | quality %s%% | all %s%%",
                 e["vintage"], e["trained_on"], e["top_hit_rate"], e["base_rate"], e.get("base_rate_all"),
                 e["blowup_top"], e["blowup_quality"], e.get("blowup_all"))
    if not wf:
        log.error("Walk-forward produced no test years")
        return 1

    holdout = prereg.lock_holdout(wf, pre, date)["vintages"] if not a.demo else {}
    final = fit(hist, cols, rr)
    coefs = dict(zip(cols, final.coef_[0]))
    hist["score_final"] = score(final, hist, cols)
    live = live_rows(records, P, rr, delisted)
    if live.empty:
        log.error("No stocks passed the gates today")
        return 1
    live["vintage"] = 0
    live = rank_features(live, cols)
    live["score"] = score(final, live, cols)
    live["pct"] = live["score"].rank(pct=True) * 100
    live = live.sort_values("score", ascending=False)
    young_live = live[live["young"]] if "young" in live else live.iloc[0:0]
    seasoned = live[~live["young"]] if "young" in live else live
    top = seasoned.head(rr["output"]["radar_size"])
    young_watch = [{"symbol": r["symbol"], "name": r["name"], "score": round(float(r["score"]) * 100, 1),
                    "listed_years": r.get("listed_years"), "mcap": _r(r["_mcap"], 0),
                    "cfo_pat3": _r(r.get("cfo_pat3"))}
                   for _, r in young_live.head(rr.get("live_filters", {}).get("young_watch_size", 15)).iterrows()]
    log.info("Young / recent listings kept off the radar: %d", len(young_live))

    write_stock_files(live, hist, records, P["series"], coefs, cols, date, log)
    everyone = []
    for _, r in live.iterrows():
        good, _w = reasons(r, coefs, cols)
        everyone.append([r["symbol"], r["name"], round(float(r["score"]) * 100, 1), _r(r["_mcap"], 0),
                         _r(100 / r["earn_yield"]) if _ok(r["earn_yield"]) and r["earn_yield"] > 0 else None,
                         _r(r.get("roce"), 1), _r(r.get("sales_cagr3"), 1), _r(r.get("pat_cagr3"), 1),
                         ", ".join(good)])
    radar = []
    for _, r in top.iterrows():
        good, weak = reasons(r, coefs, cols)
        radar.append({
            "symbol": r["symbol"], "name": r["name"], "industry": r.get("industry", ""),
            "score": round(float(r["score"]) * 100, 1), "percentile": round(float(r["pct"]), 1),
            "price": _r(r.get("price")), "mcap": _r(r["_mcap"], 0), "fy": r["fy"],
            "pe": _r(100 / r["earn_yield"]) if _ok(r["earn_yield"]) and r["earn_yield"] > 0 else None,
            **{c: _r(r.get(c)) for c in FEATURES}, "strengths": good, "watch": weak,
            "soft_flags": int(r.get("soft_flags") or 0)})
    ledger = update_ledger(date, rules_hash, radar, P, log)

    payload = {
        "date": date, "generated_at": datetime.now(IST).isoformat(timespec="seconds"),
        "demo": a.demo, "disclaimer": DISCLAIMER, "rules_hash": rules_hash,
        "settings": {"target_multiple": bt["target_multiple"], "horizon_years": bt["horizon_years"],
                     "min_listed_years": rr.get("live_filters", {}).get("min_listed_years", 5),
                     "label_mode": bt.get("label_mode", "absolute"),
                     "relative_multiple": bt.get("relative_multiple"), "absolute_floor": bt.get("absolute_floor"),
                     "top_n": bt["top_n"], "vintages": bt["vintages"], "gates": rr["gates"]},
        "universe": {"records": len(records), "delisted_records": len(delisted & set(records)),
                     "passed_gates_today": int(len(live)), "backtest_rows": int(len(hist)),
                     "backtest_delisted": int(hist["delisted"].sum()),
                     "backtest_ended_early": int(hist["ended_early"].sum()),
                     "backtest_before_quality": int(gated_rows),
                     "multibaggers_in_history": int(hist["label"].sum())},
        "prereg": {**pre, "holdout": holdout},
        "costs": rr.get("costs"),
        "backtest": {"test": [e for e in wf if e["vintage"] not in pre["holdout_vintages"]],
                     "past_picks": past, "compare": compare,
                     "model": rr["model"].get("mode"), "groups": rr["model"].get("groups")},
        "diagnostics": diag, "quality": rr["quality"],
        "weights": sorted([{"feature": c, "label": FEATURES[c][0] if w >= 0 else FEATURES[c][1],
                            "weight": round(float(w), 3), "coverage": round(coverage[c] * 100)}
                           for c, w in coefs.items()], key=lambda x: -abs(x["weight"])),
        "radar": radar,
        "young_watch": young_watch,
        "all": {"columns": ["symbol", "name", "score", "mcap", "pe", "roce", "sales_cagr3", "pat_cagr3", "strengths"],
                "rows": everyone},
        "ledger": ledger,
        "runtime_min": round((time.time() - t0) / 60, 1),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), default=float)
    (OUT_DIR / "latest.json").write_text(text)
    (OUT_DIR / f"{date}.json").write_text(text)
    runs = sorted({p.stem for p in OUT_DIR.glob("????-??-??.json")}, reverse=True)
    (OUT_DIR / "runs.json").write_text(json.dumps(runs[:24]))
    log.info("Radar: %d names; walk-forward hit rates %s; done in %.1f min", len(radar),
             [float(e["top_hit_rate"]) for e in wf], payload["runtime_min"])
    if a.telegram:
        send_telegram(payload, log)
    return 0


def send_telegram(p, log):
    import html
    import os
    import requests
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    t = p["backtest"]["test"]
    hit = sum(e["top_hit_rate"] for e in t) / len(t)
    base = sum(e["base_rate"] for e in t) / len(t)
    lines = [f"📡 <b>Multibagger Radar · {p['date']}</b>",
             f"Scanned {p['universe']['records']:,} companies. In real-time tests the top "
             f"{p['settings']['top_n']} hit {p['settings']['target_multiple']}× in "
             f"{p['settings']['horizon_years']} yrs {hit:.0f}% of the time vs {base:.0f}% at random.", ""]
    for i, r in enumerate(p["radar"][:10], 1):
        lines.append(f"{i}. <b>{html.escape(r['name'])}</b> ({html.escape(str(r['symbol']))}) · "
                     f"score {r['score']:.0f} · ₹{r['mcap'] or 0:,.0f} Cr")
        lines.append("    " + html.escape(", ".join(r["strengths"])))
    lines += ["", "Full list: https://aniketsangodcar-crypto.github.io/multibagger-radar/",
              f"<i>{html.escape(DISCLAIMER)}</i>"]
    text = "\n".join(lines)[:4000]
    if not tok or not chat:
        print(text)
        return
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=30)
    log.info("Telegram: %s", "sent" if r.ok else r.text)


def _series(block, key):
    labels = (block or {}).get("labels") or []
    vals = (block or {}).get(key) or []
    return [[l, _r(v)] for l, v in zip(labels, vals)]


def write_stock_files(live, hist, records, prices, coefs, cols, date, log):
    """One JSON per scored stock with everything the deep-dive panel shows."""
    import shutil
    if STOCK_DIR.exists():
        shutil.rmtree(STOCK_DIR)
    STOCK_DIR.mkdir(parents=True)
    by_sym = {s: d for s, d in hist.groupby("symbol")}
    for _, r in live.iterrows():
        sym = r["symbol"]
        rec = records.get(sym, {})
        good, weak = reasons(r, coefs, cols, k=5)
        pl, bs, cf = rec.get("pl") or {}, rec.get("bs") or {}, rec.get("cf") or {}
        eq = [[l, _r((a or 0) + (b or 0))] for l, a, b in zip(bs.get("labels") or [], bs.get("equity_capital") or [],
                                                             bs.get("reserves") or [])]
        fcf = [[l, _r(a + b) if _ok(a) and _ok(b) else None] for l, a, b in
               zip(cf.get("labels") or [], cf.get("cfo") or [], cf.get("cfi") or [])]
        ser = prices.get(sym) or {}
        vint = []
        if sym in by_sym:
            for v in by_sym[sym].sort_values("vintage").itertuples():
                vint.append({"vintage": int(v.vintage), "score": round(float(v.score_final) * 100, 1),
                             "ret": _r(v.ret), "hit": bool(v.label)})
        detail = {
            "symbol": sym, "name": r["name"], "industry": rec.get("industry", ""), "date": date,
            "score": round(float(r["score"]) * 100, 1), "percentile": round(float(r["pct"]), 1),
            "price": _r(r.get("price")), "mcap": _r(r["_mcap"], 0), "fy": r["fy"],
            "book_value": _r(rec.get("book_value")), "pe_screener": _r(rec.get("pe")),
            "roe_now": _r(rec.get("roe_top")), "roce_now": _r(rec.get("roce_top")),
            "promoter_now": _r(rec.get("promoter_pct")), "source": rec.get("source", ""),
            "fetched_at": rec.get("fetched_at", ""),
            "traits": [{"key": c, "value": _r(r.get(c)), "rank": round(float(r[c + "_r"]) * 100),
                        "weight": round(float(coefs[c]), 3), "label": FEATURES[c][0] if r[c + "_r"] >= 0.5 else FEATURES[c][1]}
                       for c in cols],
            "strengths": good, "watch": weak,
            "history": {
                "sales": _series(pl, "sales"), "net_profit": _series(pl, "net_profit"),
                "opm": _series(pl, "opm"), "eps": _series(pl, "eps"), "pbt": _series(pl, "pbt"),
                "interest": _series(pl, "interest"), "equity": eq,
                "borrowings": _series(bs, "borrowings"), "total_assets": _series(bs, "total_assets"),
                "cfo": _series(cf, "cfo"), "fcf": fcf,
                "roce": _series(rec.get("roce_hist"), "values"),
                "promoter": _series(rec.get("promoter_hist"), "values"),
                "price": [[k, ser[k]] for k in sorted(ser)][-156:],
            },
            "past_scores": vint,
        }
        safe = "".join(ch for ch in str(sym) if ch.isalnum() or ch in "-_&")
        (STOCK_DIR / f"{safe}.json").write_text(json.dumps(detail, separators=(",", ":"), default=float))
    log.info("Wrote %d stock deep-dive files", len(live))


def _r(v, d=2):
    return round(float(v), d) if _ok(v) else None


if __name__ == "__main__":
    sys.exit(main())
