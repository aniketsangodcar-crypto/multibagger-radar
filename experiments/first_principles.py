"""One-off test. Reads the cached data only; writes nothing. Rules were fixed before the first run on this data."""
import json, sys
from pathlib import Path
import pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"scripts"))
import data_sources as ds
from radar import vintage_rows
from radar_features import annual_index
from radar_prices import load_prices

rr = yaml.safe_load((ROOT/"rules/radar_rules.yaml").read_text())
cache, P = ds.load_cache(), load_prices(); P.setdefault("traded", {})
rec = {s: r for s, r in cache.items() if "pl" in r}
print("RECORDS", len(rec), "SERIES", len(P["series"]), "PRICES", P.get("fetched_at"))
old = {p["vintage"]: [x["symbol"] for x in p["picks"]] for p in json.loads((ROOT/"docs/data/latest.json").read_text())["backtest"]["past_picks"]}

def extra(r, y):
    i = annual_index(r, y); pl, bs = r["pl"], r.get("bs") or {}
    if i is None or i < 3: return None
    L = pl["labels"]; B = {k: dict(zip(bs.get("labels") or [], bs.get(k) or [])) for k in ("equity_capital", "reserves", "borrowings")}
    def ebit(j): return pl["pbt"][j] + (pl["interest"][j] or 0)
    def ce(j): return B["equity_capital"][L[j]] + B["reserves"][L[j]] + (B["borrowings"].get(L[j]) or 0)
    def sh(j): return pl["net_profit"][j]/pl["eps"][j]
    try:
        dE, dC, P3 = ebit(i)-ebit(i-3), ce(i)-ce(i-3), sum(pl["net_profit"][i-2:i+1])
        dil = sh(i)/sh(i-3)-1 if pl["net_profit"][i-3] > 0 and pl["eps"][i-3] > 0 else 1
        return dE, dC, P3, dil
    except (KeyError, TypeError, ZeroDivisionError, IndexError): return None

money = lambda s: round(s.mean()*1e5)
for y in rr["backtest"]["vintages"]:
    d = vintage_rows(rec, P, y, rr, set()).set_index("symbol")
    rows = {}
    n_data = 0
    for s, f in d.iterrows():
        e = extra(rec[s], y)
        if not e: continue
        n_data += 1; dE, dC, P3, dil = e
        if P3 <= 0 or dE <= 0 or dil > .10 or not f.de <= 1 or not f.cfo_pat3 >= .7: continue
        rows[s] = dict(inc=min(dE/dC, 1) if dC > 0 else 1, eng=dE/P3, ey=f.earn_yield, gp=dE/P3*f.earn_yield)
    x = pd.DataFrame(rows).T; r = x.rank(pct=True)
    x["score"] = ((r.inc+r.eng)/2 + (r.ey+r.gp)/2)/2
    top = x.sort_values("score", ascending=False).index[:10]; o = [s for s in old[y][:10] if s in d.index]; q = d[d.quality]
    print("YEAR", json.dumps(dict(year=y, gated=len(d), have_data=n_data, eligible=len(x), stopped_early=int(d.ended_early.sum()),
        fp3=money(d.ret[top]), fpnow=money(d.ret_to_now[top]), radar3=money(d.ret[o]), radarnow=money(d.ret_to_now[o]), radar_n=len(o),
        elig3=money(d.ret[x.index]), elignow=money(d.ret_to_now[x.index]), qual3=money(q.ret), qualnow=money(q.ret_to_now),
        all3=money(d.ret), allnow=money(d.ret_to_now), fp50_3=money(d.ret[x.sort_values("score", ascending=False).index[:50]]),
        fp50_now=money(d.ret_to_now[x.sort_values("score", ascending=False).index[:50]]),
        ten_x_all=int((d.ret_to_now >= 10).sum()), ten_x_quality=int((q.ret_to_now >= 10).sum()), ten_x_elig=int((d.ret_to_now[x.index] >= 10).sum()))))
    for s in top: print("PICK", y, s, "|", d.name[s] if False else d.at[s, "name"], "|", round(d.at[s, "ret"], 2), round(d.at[s, "ret_to_now"], 2), "| radar15" if s in old[y] else "|")
    for s, f in d.sort_values("ret_to_now", ascending=False).head(10).iterrows():
        print("WIN", y, s, "|", f["name"], "|", round(f.ret, 2), round(f.ret_to_now, 2), "| mcap", round(f._mcap), "quality" if f.quality else "-", "eligible" if s in x.index else "-", "FP" if s in top else "-", "RADAR" if s in old[y] else "-")
