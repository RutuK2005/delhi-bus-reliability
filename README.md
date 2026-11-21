# delhi-bus-reliability

[![CI](https://github.com/RutuK2005/delhi-bus-reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/RutuK2005/delhi-bus-reliability/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Anyone who takes buses in Delhi knows the pattern: you wait 30 minutes, then three buses
of the same route show up together. That is bus bunching. Once one bus falls a little
behind, more people are waiting at each stop for it, so it slows down further, while the
bus behind it finds empty stops and catches up. The timetable might say "every 8 minutes",
but what riders get is a burst followed by a long gap.

I wanted to measure how bad this actually is, so this project takes stop-arrival data for
Delhi buses, works out headways (the time between consecutive buses at a stop), flags
bunching and long gaps, and trains a model to predict arrival times. It runs on three
months of real historical data now, and has a poller for the Delhi Open Transit Data
real-time feed for when I get an API key.

![String diagram of route 534](docs/string_diagram.png)

Each line above is one bus on route 534 going up the route over a morning. Evenly spaced
parallel lines would be good service. Red dots are arrivals that came less than a quarter
of the usual headway after the previous bus. You can see pairs of buses glued together for
25+ stops (07:10 to 07:50, and again after 10:00), with empty stretches around them. This is a
normal day, not a cherry-picked one: `busrel plot` picks the day with the median bunching
rate for that time window.

## How it works

```mermaid
flowchart LR
    H[IIIT-Delhi xlsx files] --> E[(stop-arrival events<br/>Parquet)]
    L[OTD GTFS-Realtime feed] --> P[(raw positions<br/>Parquet by date)]
    P --> S[snap to nearest stop<br/>using static GTFS] --> E
    E --> A[headways, bunching,<br/>segment variability]
    E --> M[ETA model]
    A --> D[CLI tables + FastAPI dashboard]
    M --> D
```

Both data sources end up in the same table: one row per bus arriving at a stop
(`service_day, route, direction, vehicle_id, trip_id, stop_seq, stop_id, arrived_at`).
Everything after that doesn't care where the data came from.

- **Historical loader** downloads the dataset zip once, reads all 184 sheets, splits each
  bus's day into trips, and cleans it (duplicates, out-of-order times, trips that cross
  midnight, fragments under 5 stops).
- **Live poller** fetches the VehiclePositions protobuf every 30 s (never faster than 20 s),
  with timeouts and retry with backoff, and appends each poll to Parquet partitioned by
  date. `busrel snap` then matches each position to the nearest stop on its trip (haversine,
  60 m radius) and keeps the first position at each stop as the arrival.
- **Headways** are computed with a DuckDB window function (`LAG` over each stop's arrivals).
  A headway is **bunched** if it's under 25% of the median headway for that stop and hour
  of day, and a **long gap** if it's over 2x. Both thresholds are CLI flags.
- **ETA model** is a scikit-learn `HistGradientBoostingRegressor` that predicts the time from
  a bus's current stop to a stop further along. Features are route, direction, from/to
  stop, number of stops, hour, a weekday proxy, the historical median for that stretch, and
  how long the last bus to finish the same stretch took (plus how long ago that was). Only
  buses that had already reached the destination before the prediction time count, so
  there's no peeking at the future.
- **Dashboard** is a single HTML page served by FastAPI, with Chart.js charts, an animated
  replay of any service day (the string diagram above, drawn as it happens), and a Leaflet
  map of live buses coloured by bunched/normal once live data exists.

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

busrel fetch-history                # downloads ~19 MB into data/, writes data/processed/events.parquet
busrel analyze --route 534          # bunching tables in the terminal
busrel plot                         # regenerates docs/string_diagram.png
busrel train-eta                    # trains on months 1-2, tests on month 3, saves to models/
busrel serve                        # dashboard at http://127.0.0.1:8000
```

For live data, get a free key from https://otd.delhi.gov.in and download the static GTFS
zip from https://otd.delhi.gov.in/data/static/:

```bash
export OTD_API_KEY=your-key       # Windows: set OTD_API_KEY=your-key
busrel poll --interval 30           # Ctrl+C to stop
busrel snap path/to/GTFS.zip        # positions -> stop-arrival events
busrel serve
```

Without a key, `busrel poll` just tells you how to get one; everything else still works.
Tests and lint: `pytest` and `ruff check .` (the tests use small synthetic data and never
touch the network).

## What I found

All numbers below come from running the commands above on the full dataset: 924,375 raw
rows, 923,102 events after cleaning, 21,127 trips over 92 service days.

**Bunching is common and it roughly doubles the wait.** If buses were evenly spaced, a
rider arriving at a random time would wait half the average headway. With real headways
the expected wait is E[h²] / 2E[h], which punishes uneven gaps:

| route | direction | median headway | bunched | long gaps | wait if evenly spaced | actual expected wait |
|---|---|---|---|---|---|---|
| 534 | up | 8.3 min | 13.5% | 22.9% | 5.9 min | 12.3 min |
| 534 | down | 8.6 min | 13.6% | 22.3% | 5.9 min | 11.9 min |
| 425 | up | 27.4 min | 10.8% | 19.0% | 18.0 min | 31.5 min |
| 425 | down | 27.3 min | 11.2% | 19.1% | 18.0 min | 32.9 min |

**It gets worse through the day.** On route 534 the bunched share goes from 9.9% of
headways at 07:00 to 13.0% by 11:00, 15.9% at 18:00 and 18.7% at 21:00. Route 425 goes
from 7.9% at 07:00 to around 15% in the late afternoon and evening (14.8% at 16:00, 14.9%
at 19:00). This fits how bunching works: small delays compound as the day goes on, and nothing in
the data looks like they get corrected.

**The worst stop-hours** are all in the evening. The top one is stop 56, the last stop of
route 534 down, at 21:00 (27.6%), but that's partly a terminal effect since buses wait there.
Just before it, stops 49 to 51 around 21:00 have about 23 to 24% of headways bunched, and
stop 15 at 20:00 is at 23.7%.

**ETA model vs baselines** on the held-out month 3 (31 days, 938,947 predictions; the
bus-ahead feature was available for 95.7% of them):

| horizon | historical median (MAE / P90) | bus ahead (MAE / P90) | model (MAE / P90) |
|---|---|---|---|
| 1-5 stops | 1.25 / 2.83 min | 1.26 / 2.77 min | 1.06 / 2.30 min |
| 6-15 stops | 3.22 / 7.83 min | 2.93 / 6.67 min | 2.48 / 5.58 min |
| 16+ stops | 7.38 / 17.78 min | 6.61 / 15.22 min | 5.07 / 11.48 min |
| all | 3.30 / 8.95 min | 3.04 / 7.82 min | 2.44 / 6.13 min |

Just copying the bus ahead already beats the historical median for longer trips, which
says recent conditions matter more than "what usually happens at this hour". The model
combines both and cuts overall MAE by 26% vs the historical median and 20% vs the bus
ahead, with the biggest gain on long trips where the P90 error drops from about 18 to 11.5
minutes.

## Limitations

- The historical data has no coordinates and no calendar dates, only stop sequence numbers
  and Month/Day indices. I treat Day N of Month M as service day `M*100 + N` and use "days
  since the start of the data mod 7" as a weekday stand-in, which assumes the days are
  consecutive.
- Only two routes (425 and 534). Headways on 425 are long, so its per-stop medians are
  noisier.
- When a tracker drops out, that bus misses some stops and the next bus's headway at those
  stops looks longer than it really was. Some of the long-gap share is this, not real gaps.
- The live pipeline is tested only on synthetic GTFS and synthetic protobuf feeds so far. I
  don't have a key yet, so I haven't seen how often real `trip_id`s match the static feed.
- Static GTFS `stop_times` in the Delhi feed are rough estimates (constant speed), so I only
  use static GTFS for stop locations and order, never as a schedule.

## TODO

- Run the poller for a couple of weeks and compare live bunching rates with the historical ones.
- Use the trained ETA model on live events in the dashboard (predictions per bus).
- Map the historical stop numbers of route 534 to real GTFS stops so the replay can sit on the map.

## Data and credits

- Historical data: the IIIT-Delhi bus dataset from https://bus-data.github.io, described in
  "Benchmark Dataset for Timetable Optimization of Bus Routes in the City of New Delhi"
  (arXiv:1910.08903). It isn't included in this repo; `busrel fetch-history` downloads it.
- Live and static GTFS data: Delhi Open Transit Data, https://otd.delhi.gov.in. The project
  only stores vehicle positions (vehicle id, trip, location, time). Nothing about passengers
  is in the feed or stored here.
- Map tiles: OpenStreetMap contributors.

Code is MIT licensed, see [LICENSE](LICENSE).
