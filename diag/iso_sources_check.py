"""Temporary check, round 2: MISO and SPP history, and how the operators' own
daily load compares with the EIA-930 daily load the models were trained on."""
import datetime as dt, json, time, io, inspect
import requests, pandas as pd, gridstatus
from huggingface_hub import HfApi, hf_hub_download

S = requests.Session()
d = dt.date.today() - dt.timedelta(days=2)
ymd = d.strftime("%Y%m%d")

print("== MISO methods:", [m for m in dir(gridstatus.MISO) if "load" in m.lower()], flush=True)
for suffix in ("rf_al.xls", "df_al.xls"):
    u = f"https://docs.misoenergy.org/marketreports/{ymd}_{suffix}"
    try:
        r = S.get(u, timeout=30)
        print(f"MISO {suffix}: HTTP {r.status_code} type={r.headers.get('Content-Type')} bytes={len(r.content)}", flush=True)
        if r.ok:
            for engine in ("xlrd", "openpyxl"):
                try:
                    x = pd.read_excel(io.BytesIO(r.content), header=None, engine=engine)
                    print(f"  parsed with {engine}: shape={x.shape}")
                    print(x.head(12).to_string()[:2500])
                    print(x.tail(6).to_string()[:1500], flush=True)
                    break
                except Exception as e:
                    print(f"  {engine} failed: {type(e).__name__} {str(e)[:150]}")
    except Exception as e:
        print(f"MISO {suffix}: EXC {e}")

print("== SPP methods:", [m for m in dir(gridstatus.SPP) if "load" in m.lower()], flush=True)
FB = "https://marketplace.spp.org/file-browser-api/"
for fs in ("hourly-load", "load-forecast-mid-term", "historical-load"):
    try:
        r = S.get(FB, params={"fsName": fs, "path": f"/{d.year}/{d.month:02d}/", "type": "folder"}, timeout=20)
        body = r.text[:600]
        print(f"SPP list {fs}: HTTP {r.status_code} :: {body}", flush=True)
    except Exception as e:
        print(f"SPP list {fs}: EXC {e}")
try:
    r = S.get(FB, params={"fsName": "hourly-load", "path": "/", "type": "folder"}, timeout=20)
    print("SPP hourly-load root:", r.status_code, r.text[:600], flush=True)
except Exception as e:
    print("SPP root EXC", e)

# Calibration: EIA daily actuals saved in the public Space's forecast caches on Dec 18 (before the block)
api = HfApi()
commits = api.list_repo_commits("JollyAkshay/grid-dashboard", repo_type="space")
cut = pd.Timestamp("2026-12-18T19:00Z")
rev = next(c for c in commits if pd.Timestamp(c.created_at) < cut)
print("== Space revision used:", rev.commit_id[:10], rev.created_at, flush=True)
mk = {"caiso": gridstatus.CAISO, "ercot": gridstatus.Ercot, "nyiso": gridstatus.NYISO, "isone": gridstatus.ISONE}
for iso, cls in mk.items():
    try:
        p = hf_hub_download("JollyAkshay/grid-dashboard", f"api_cache/{iso}_forecast_cache.json", repo_type="space", revision=rev.commit_id)
        eia = json.load(open(p)).get("comparison", {}).get("actual", {})
        days = sorted(eia)[:-1]  # drop the last, possibly partial, day
        t0 = time.time()
        df = cls().get_load(days[0], end=(pd.Timestamp(days[-1]) + pd.Timedelta(days=2)).strftime("%Y-%m-%d"))
        tcol = "Interval Start" if "Interval Start" in df.columns else "Time"
        s = df.set_index(pd.to_datetime(df[tcol], utc=True))["Load"].astype(float)
        hourly = s.groupby(s.index.floor("h")).mean()
        daily = hourly.groupby(hourly.index.date).agg(["mean", "count"])
        rows = []
        for k in days:
            kd = dt.date.fromisoformat(k)
            if kd in daily.index and daily.loc[kd, "count"] >= 23:
                rows.append((k, eia[k], round(daily.loc[kd, "mean"] / 1000, 3)))
        ratios = [b / a for _, a, b in rows]
        print(f"{iso}: {len(rows)} days, fetch {time.time()-t0:.0f}s, ratio iso/eia mean={sum(ratios)/len(ratios):.4f} min={min(ratios):.4f} max={max(ratios):.4f}", flush=True)
        for r_ in rows:
            print("   ", r_)
    except Exception as e:
        print(f"{iso}: calibration FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
