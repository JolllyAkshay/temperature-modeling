"""Temporary check: can a GitHub runner read each grid operator's own public
hourly load (through the open-source gridstatus library)? No keys used."""
import datetime as dt
import gridstatus
import pandas as pd

day = pd.Timestamp(dt.date.today() - dt.timedelta(days=2))
isos = {
    "PJM": gridstatus.PJM,
    "CAISO": gridstatus.CAISO,
    "ERCOT": gridstatus.Ercot,
    "MISO": gridstatus.MISO,
    "NYISO": gridstatus.NYISO,
    "ISONE": gridstatus.ISONE,
    "SPP": gridstatus.SPP,
}
print("gridstatus", gridstatus.__version__, flush=True)
for name, cls in isos.items():
    try:
        iso = cls()
    except Exception as e:
        print(f"{name}: init FAIL {type(e).__name__}: {str(e)[:200]}", flush=True)
        continue
    for d in (day, "latest" if name == "MISO" else "today"):
        try:
            df = iso.get_load(d)
            print(f"{name} {d}: rows={len(df)} cols={list(df.columns)}", flush=True)
            if len(df):
                print("   first:", df.iloc[0].to_dict(), flush=True)
                print("   last: ", df.iloc[-1].to_dict(), flush=True)
                if "Load" in df.columns:
                    print("   mean Load:", round(float(df["Load"].mean()), 1), flush=True)
        except Exception as e:
            print(f"{name} {d}: FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
