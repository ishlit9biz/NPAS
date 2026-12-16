# Network Performance Analysis (prototype)

One router, two WAN lines (WAN 1, WAN 2). Reads numeric readings (latency, bandwidth, temperature) from a
simulated live feed and shows **Good / Check / Problem / No data** for WAN 1, WAN 2 and the Router.

* **Problem**: a fixed limit is broken, a line is down, or readings have stopped.
* **Check**: nothing is over a limit, but a reading is unusually high for the current traffic and time of day, and has
  stayed that way. Found by comparing each reading with what a Random Forest model, trained on 18 healthy days, expects.
  A Check says what is unusual, not why.
  A Check is also raised when **traffic** on WAN 1, WAN 2 or the LAN is far higher or far lower than ever seen on a healthy
  day at that time of day (see "Traffic check" below).

## Run it
    pip install numpy pandas scikit-learn flask matplotlib joblib
    python run.py --fresh        # then open http://127.0.0.1:5000
The zip already contains the data and the trained model. To recreate them:
    python generator.py          # synthetic readings + answer key of hidden faults
    python train.py              # learns "normal" from the first 18 healthy days (about 2 minutes)
To replay the new, never-tuned test set instead: `python run.py --final-test --fresh`.
Options for run.py: `--speed 96` (faster replay), `--fixed-only` (switch the learned checks off = the plain baseline),
`--headless` (no page; prints every alert). Without `--fresh` a restart carries on where it stopped.
On Mac/Linux use `python3` / `pip3`.

## Check it
    python check_day2.py         # 32 checks: plain fixed-limit pipeline, restart safety, jump, API
    python check_day3.py         # 27 checks: learned Checks, no false Checks on glitches/busy periods, restart, page data
    python check_day4.py         # 22 checks: new name, time-to-limit estimate, hints, restart mid-Check
    python check_day5.py         # 24 checks: traffic check, restart mid-Check, page data, frozen files unchanged
    python check_day6.py         # 15 checks: the ranked 'Needs attention' panel (ordering rules, trend-text reading, live scenarios)
    python final_eval.py         # THE clean score: new data, frozen settings, run once (results_final.txt)
    python quick_eval.py         # first-look results table (also saved in results_day3.txt)
    python eval_trend.py         # how accurate the time-to-limit estimate is (results_trend.txt)
    python experiment_iforest.py # Isolation Forest experiment with a keep-or-drop rule (results_iforest.txt)
Each check_* script should end with ALL PASSED.

## Files
| File | Job |
|---|---|
| config.py | every setting and limit in one place |
| generator.py, validate_data.py | synthetic readings with labelled faults, and sanity checks |
| features.py | the inputs the model sees (current + smoothed traffic, time of day); used for training and live |
| train.py | learns expected temperature / latency; measures normal spread out-of-sample; saves models/expected.joblib |
| analyzer.py | per-reading fixed-limit rules, "router silent" alert, alert merging |
| ml_analyzer.py | expected-vs-actual gap, persistence test, Check state, "outside experience" pause |
| engine.py, store.py | simulated live feed, background loop, SQLite storage that survives a restart |
| app.py, web/index.html, run.py | the status page and the one-command start |
| train_traffic.py, models/traffic.joblib | learns usual traffic (time of day + weekend) and the high / low limits from the 18 healthy days |
| generator_test.py, data/final_test.csv, data/final_faults.csv | the NEW test set: other seed, other busy periods, other faults, expected outcome written per event |
| freeze.py, FROZEN.json | hashes of code, models, settings and old data, taken before the new data was made |
| final_eval.py, results_final.txt, check_day5.py | the one-shot evaluation and its checks |
| quick_eval.py, eval_trend.py, experiment_iforest.py | results tables and experiments |
| check_day2.py, check_day3.py, check_day4.py | automatic checks |

## How a Check is decided
1. The model predicts what the reading should be for the current traffic and time of day.
2. gap = actual - expected. Only the bad direction counts (hotter, slower).
3. The gap must exceed k x the normal spread, a minimum size, and (temperature) 1.5x the largest normal gap seen.
4. At least 8 of the last 10 readings must pass 3 (a single odd reading never raises anything).
5. If the load driving that reading is higher than the healthy history covers (99.5th percentile), the check is
   paused and the page says so, because the model cannot say what is normal there.

## What a Check also tells you
* **Trend.** If the gap is clearly growing, the card says by how much per hour. For temperature it also estimates when the
  70 C limit would be reached, following the usual daily traffic pattern. On the simulated fan failure the estimate was
  within 3.4 hours of the truth and slightly early; it only appears about 13 hours before the limit, because the first part
  of a slow rise is hidden in the daily noise. For latency there is no hours figure, because 100 ms is only a monitoring
  threshold, not a physical limit.
* **What to check first.** A short hint chosen from WHICH readings are unusual together (cooling, router load, one line,
  both lines). It is a hypothesis to start from, not a diagnosis.

## Traffic check (Day 5)
For WAN 1, WAN 2 and the LAN the system learns what traffic is usual for the time of day and weekday (a small Random Forest that
sees time only, because traffic cannot be explained by itself). A reading is judged by its smoothed (about 30 min) ratio to usual,
and must stay beyond the limit for 15 readings in a row.
* **Limits come only from the 18 healthy days**: the most extreme healthy value, with a 15 % margin, and never tighter than +50 % / -33 %
  (a smaller change is not worth a person's attention). WAN 1 high 1.68x, WAN 2 high 1.70x, both low 0.67x. The LAN is judged by Mbps
  above usual on the high side (backups are additive): limit 518 Mbps. LAN low is 0.23x, deliberately loose, see limits below.
* A line that is down is not judged (it is already a Problem). The card says e.g. "WAN 2 traffic is 5 Mbps, only 22% of the 43 Mbps usual for
  this time of day" and gives a hint (hypothesis, not diagnosis). LAN has no card of its own: its Check shows on the Router card, and the
  alert list says "LAN".
* The earlier temperature / latency models and settings were **not touched**: `models/expected.joblib` is byte-identical to Day 4.

## Needs attention panel (Day 6)
A ranked list at the top of the page: one row per part (WAN 1, WAN 2, Router) that is not Good, with the reason, the trend and the
"what to check first" hint. Order: limit broken (Problem), then readings stopped, then Checks; inside each group the **soonest estimated
time-to-limit** first, then "still getting worse" without an estimate, then the item open longest; a full tie keeps WAN 1, WAN 2, Router.
* It is an **order of attention, not a probability of failure**; no risk score is invented.
* It is page-only (`web/index.html`): it reads what the analyzer already reports, so detection, models and the frozen evaluation are unchanged.
* The temperature time-to-limit estimate (Day 4) is shown only while the last two hours clearly rise, so it can drop out for a while
  and come back; the ranking follows it. Not changed, because the analyzer is frozen.

## Final evaluation: new data, settings frozen, run once
1. Everything that decides behaviour was hashed in `FROZEN.json` (code, models, settings, old data) **before** the new data existed.
2. `generator_test.py` made 30 new days (other seed, other busy periods and backups, other faults, different times and shapes),
   with the expected outcome of every event written into `data/final_faults.csv`.
3. `final_eval.py` refuses to run if any frozen file changed, replays the whole set once and scores it by rules written in its header.
   The only edits after the first run would have been to the script's bugs, never to settings; none were needed.

| | result |
|---|---|
| False Checks on 18 fresh healthy days | **0** (the fixed limits alone gave 10 alerts there: busy lines and latency) |
| Faults found | **8 of 8**: 5 traffic faults (high and low, WAN 1, WAN 2, LAN, both lines), the fan failure, the WAN 2 degradation, the router overload |
| Quiet events kept quiet | **9 of 9**: 5 sensor glitches, a WAN cut, a power loss, a busy afternoon, a backup (the cut and power loss are still caught by the fixed limits) |
| False Checks in the 12 test days | **0** |
| Fixed limits on the traffic faults | nothing fired for any of the 5 |

Detection times (after the fault began): WAN 1 night surge +16 min, WAN 2 drop +25 min, both lines low +28 min, LAN storm +39 min,
LAN low **+135 min**. Fan failure: Check 22.5 h before the shutdown, but 8 h after the fan started to fail. WAN 2 degradation: 8.3 h before the line dropped.
One fault, a +35 % rise on WAN 1, was not flagged; that is by design (below the +50 % the system ignores) and was labelled "not scored" in advance.
Full table: `results_final.txt`.

## Tried and dropped
An Isolation Forest (second ML model, looking at all four gaps together) was tested with a keep-or-drop rule set in advance.
It raised no false alarms but found nothing the current check does not, and was 40 minutes late on the one fault it caught,
so it is not part of the system. See results_iforest.txt.

## Honest limits
* The data is simulated. Results show the method works on this kind of fault, not how it performs on a real network.
* `quick_eval.py` Part B (old test days) is a development check: the temperature / latency settings were adjusted after looking at it.
  The clean score is `final_eval.py` on new data, with every setting frozen first. Its limits: only 8 scored faults and one run, so
  "0 false alarms" means "none seen in 30 days", not "none ever"; and the new data comes from the same simulator family
  (same daily shape, same kind of noise), so it tests new faults, not a new world.
* The LAN-low limit is loose (0.23x): in the 18 healthy days the backups happened to fall mostly on weekend nights, which makes
  "usual" LAN traffic there uncertain. A LAN drop to 10 % was found but 135 min late.
* The traffic check says traffic is unusual, not whether that is bad: a real event, a new service or a holiday would also raise a Check.
  Real traffic varies far more than this simulator's (about +/-5 %), so real limits would be wider.
* Room temperature is not recorded, so a warm room and a weak fan look alike.
* Sudden failures (cable cut, power loss) are detected, not predicted.
