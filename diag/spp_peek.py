"""Temporary: what rows the SPP hourly-load file holds, to total it correctly."""
import datetime as dt, gridstatus, pandas as pd
df = gridstatus.SPP().get_hourly_load(pd.Timestamp(dt.date.today() - dt.timedelta(days=2)))
print(df.head(12).to_string())
for c in ("Balancing Area Name", "Control Zone Name", "Forecast Area Type"):
    print(c, sorted(df[c].astype(str).unique())[:40])
print(df.groupby(["Forecast Area Type"])["Load"].sum() / df["Interval Start"].nunique())
