# Load forecast accuracy against published results

Compiled Dec 17, 2026 for PR #2. All of this repo's numbers below are from
`results/forecast_skill/long_lead/` (the "refit" model: same class and
features as the live model, fit on the first 80% of each ISO's training days
and scored on the last 20%, with GEFS ensemble-mean weather).

## First, a correction to this repo's own numbers

The live models on the Space score as well on the "held-out" test days as on
their training days (one-day-ahead MAPE with observed inputs):

| ISO | Live model, training days | Live model, test days | 80% refit, training days | 80% refit, test days |
|---|---|---|---|---|
| CAISO | 0.29 | 0.38 | 0.20 | 1.91 |
| PJM | 0.34 | 0.37 | 0.21 | 2.56 |
| ERCOT | 0.26 | 0.29 | 0.18 | 2.08 |
| MISO | 0.31 | 0.33 | 0.18 | 1.79 |
| NYISO | 0.65 | 0.70 | 0.46 | 2.93 |
| ISO-NE | 0.86 | 0.87 | 0.66 | 3.11 |
| SPP | 0.64 | 0.70 | 0.47 | 2.69 |

So the live models were fit on the test days too. `retrain_quantile.py`
(and `train_ercot_miso.py` for ERCOT and MISO) call `model.fit()` on every row
of the training file. Every backtest number scored with the live model,
including the first table in PR #2, is optimistic. The honest numbers are the
refit ones below.

## This repo, honest (refit model, GEFS ensemble mean, daily-mean load)

MAPE %, by lead day:

| ISO | Day 1 | Day 2 | Day 7 | Day 8 | Day 15 | Days 8-15 avg | Day 1, perfect weather |
|---|---|---|---|---|---|---|---|
| CAISO | 2.06 | 2.64 | 2.61 | 2.92 | 3.43 | 3.23 | 1.84 |
| PJM | 2.77 | 3.41 | 4.65 | 5.25 | 7.51 | 6.55 | 2.91 |
| ERCOT | 2.21 | 2.64 | 5.11 | 5.86 | 8.81 | 7.63 | 1.90 |
| MISO | 1.83 | 2.33 | 3.28 | 3.37 | 5.03 | 4.33 | 1.73 |
| NYISO | 3.28 | 3.82 | 4.91 | 5.44 | 7.27 | 6.43 | 3.21 |
| ISO-NE | 4.38 | 5.11 | 5.82 | 6.79 | 8.18 | 7.25 | 4.06 |
| SPP | 2.72 | 3.41 | 5.37 | 5.56 | 7.82 | 6.80 | 2.82 |

Test windows: CAISO and PJM Nov 2025 to Mar 2026; ERCOT and MISO Dec 2025 to
May 2026; NYISO, ISO-NE and SPP Jul 2025 to Jul 2026.

## Published figures

| Source | Region | Horizon | Period | Metric | Published | This repo (same region and lead) |
|---|---|---|---|---|---|---|
| [PJM Operating Committee, operating metrics, Sep 11 2025](https://www.pjm.com/-/media/DotCom/committees-groups/committees/oc/2025/20250911/20250911-item-03---operating-metrics.pdf) | PJM | Day-ahead (18:00 forecast) | Aug 2025 | Hourly error 1.37%, peak-hour error 1.80% | 1.37% | 2.77% day 1, daily mean |
| [PJM Operating Committee, system operations report, Nov 5 2026](https://www.pjm.com/-/media/DotCom/committees-groups/committees/oc/2026/20261105/20261105-item-06---system-operations-report---presentation.pdf) | PJM | Day-ahead | Oct 2026 | Hourly error 0.98%, peak-hour error 1.09% | 0.98% | 2.77% |
| [Distill, "The Perfect-Information Gap", Jun 22 2026](https://www.distill.energy/insights/perfect-information-gap) (ERCOT's own mid-term load forecast vs actuals) | ERCOT | 1, 2 and 7 days | Jan 2024 to Jun 2026 | Hourly MAPE | 2.20% / 2.48% / 4.20% | 2.21% / 2.64% / 5.11% |
| [Enverus, Dec 14 2026](https://www.enverus.com/blog/precision-power-forecasting-enverus-outperforms-nyiso-and-spp-load-forecasts-through-november-holidays/) | NYISO | Day-ahead | Nov 2026 | Monthly MAPE | NYISO 2.43%, Enverus 1.66% | 3.28% |
| same | SPP | Day-ahead | Nov 2026 | Monthly MAPE | SPP 1.45%, Enverus 1.42% | 2.72% |
| [Enverus, Feb 24 2026](https://www.enverus.com/blog/precision-power-forecasting-enverus-delivers-superior-pjm-load-forecasts-amid-late-january-cold-stress/) | PJM | Day-ahead | Late Jan 2026 cold snap | MAPE | PJM 3.89%, Enverus 1.83% | 2.77% (whole winter) |
| [Enverus, ERCOT Oct 2025](https://www.enverus.com/blog/power-market-insights-ercot-load-and-renewable-forecasting-outperforming-the-iso-forecasts/) | ERCOT | Day-ahead | Late Oct 2025 | MAPE | ERCOT 3.06%, Enverus 2.33% | 2.21% (Dec to May) |
| [Enverus, MISO April 2025 freeze](https://www.enverus.com/blog/enverus-load-forecast-outperforms-iso-with-1-25-in-misos-late-season-freeze) | MISO | Not stated | Apr 4 to 11, 2025 | MAPE, all hours | MISO 3.71%, Enverus 1.03% | 1.83% (Dec to May) |
| [The Trading Tools forecast-accuracy tracker](https://www.thetrading.tools/forecast-accuracy) (EIA-930 balancing-authority forecasts) | Lower 48 total | Day-ahead | 2016 to Dec 15 2026 | Hourly MAPE; daily miss | 1.9% hourly; 1.4% typical daily miss over 12 months | 1.8% to 4.4% by ISO |
| [NYISO, Day-Ahead Load Forecast, Oct 27 2011](https://www.nyiso.com/documents/20142/1399297/Agenda_4_DAM_Load_Forecast.pdf/29dc825b-1896-5a1c-4e55-88a8831eb9c6) | NYISO | Day-ahead | Jun 2011 | MAPE | 2.57%; 1.84% with actual weather | 3.28%; 3.21% with actual weather |
| [Ludwig, Arora and Taylor, J. Oper. Res. Soc.](https://users.ox.ac.uk/~mast0315/LoadEnsembles_JORS.pdf) | Great Britain, midday load | 1 to 6 days | 2017 | MAPE | 5.0% to 5.3% with ECMWF ensembles; 6.7% to 6.9% with no weather | Not comparable (one hour of the day, another grid) |
| [Bloomfield et al., Earth Syst. Sci. Data 13, 2021](https://essd.copernicus.org/articles/13/2259/2021/) | 28 European countries | Weeks 1 to 4 | 2016 to 2017 hindcasts | Anomaly correlation | About 0.8 in week 1 (days 5 to 11), steep drop into week 2 | Same shape: error roughly doubles from day 1 to day 15 |

## Where the model stands

- **Day 1: behind every ISO with a published number.** PJM's own day-ahead hourly
  error was 0.98% to 1.37%; this model's daily error is 2.77%. ERCOT's own
  forecast is 2.20% hourly against 2.21% here, but a daily-mean error should
  be well below an hourly one, so this is behind too. NYISO (2.43% vs 3.28%)
  and SPP (1.45% vs 2.72%) are the same. Even with perfect weather the model
  is at 1.7% to 4.1%, so the gap is the model, not the weather input.
- **Day 7: behind ERCOT** (4.20% hourly vs 5.11% daily). No other ISO publishes
  a 7-day number that I found.
- **Days 8 to 15: no published US benchmark.** ISOs publish forecasts out to 7
  days (MISO shares daily peaks 31 days out but publishes no accuracy, per its
  [June 2024 IURC slides](https://in.gov/iurc/files/Load-Forecast-Development-and-Use-at-MISO.pdf)),
  and the research I found reports skill scores, not MAPE. This repo's 3.2% to
  7.6% there is only comparable with itself. The useful benchmark is a
  normal-weather forecast for the same days, which isn't scored yet.
- **Against vendors:** Enverus reports 1.0% to 2.3% day-ahead in the weeks it
  chose to publish. Those are self-selected and short, but they are well ahead.

## Why the comparison isn't like for like

- **Hourly vs daily.** Published ISO figures are hourly (or peak-hour) MAPE.
  This repo forecasts daily mean load, where hourly errors partly cancel, so
  its MAPE should be lower than an hourly MAPE of equal skill. That makes the
  gaps above larger, not smaller.
- **Periods differ.** ISO figures are single months or multi-year averages;
  this repo's test windows are 5 to 12 months and differ by ISO. Winter cold
  snaps and summer peaks dominate error.
- **Information.** ISOs update through the day with same-day load and
  weather and several weather models. This backtest issues once a day from
  the 00Z GEFS ensemble mean, while production uses the deterministic GFS.
- **Staleness.** The refit model is fit on the first 80% of days, so by the
  end of a 12-month test window it is a year out of date. That inflates its
  error, mostly as bias (PJM is 2 GW low at day 1 even with perfect weather,
  as load grew about 4.5% year on year). A walk-forward test that refits
  monthly would be fairer to the model and closer to how it would run.
- **Vendor and blog figures** are self-reported, often for weeks picked to
  show a win, and their metric definitions aren't always stated.
