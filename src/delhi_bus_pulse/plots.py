"""Static PNG of the string diagram for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


def _hhmm(x: float, _pos: int | None = None) -> str:
    return f"{int(x // 3600) % 24:02d}:{int(x % 3600 // 60):02d}"


def plot_string_diagram(data: dict, out: Path, start_h: int = 7, end_h: int = 11) -> Path:
    """Draw every trip as a line in time (x) vs stop sequence (y), bunched arrivals in red."""
    lo, hi = start_h * 3600, end_h * 3600
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=130)
    for trip in data["trips"]:
        pts = [p for p in trip["points"] if lo - 1800 <= p[0] <= hi + 1800]
        if pts:
            xs, ys = zip(*pts, strict=True)
            ax.plot(xs, ys, color="#3b6ea5", lw=1.1, alpha=0.8)
    b = [r for r in data["bunched"] if lo <= r["arrived_at"] <= hi]
    if b:
        ax.scatter(
            [r["arrived_at"] for r in b],
            [r["stop_seq"] for r in b],
            s=9,
            color="#d62728",
            zorder=3,
            label="bunched arrival (headway < 25% of usual)",
        )
        ax.legend(loc="upper left", framealpha=0.95)
    day = data["service_day"]
    ax.set_title(
        f"Route {data['route']} ({data['direction']}), month {day // 100} day {day % 100}: "
        "every line is one bus"
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.5, data["max_seq"] + 0.5)
    ax.set_xticks(range(lo, hi + 1, 1800))
    ax.xaxis.set_major_formatter(FuncFormatter(_hhmm))
    ax.set_xlabel("time of day")
    ax.set_ylabel("stop number along the route")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
