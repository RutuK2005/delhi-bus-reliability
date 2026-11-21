"""Command line entry point: ``busrel <command>``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from . import analytics, config, history

app = typer.Typer(add_completion=False, help="Delhi bus bunching, reliability and ETA.")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _show(title: str, df: pd.DataFrame) -> None:
    typer.secho(f"\n{title}", bold=True)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        typer.echo(df.to_string(index=False) if len(df) else "(no rows)")


def _load_headways(route: str | None, bunch_ratio: float, gap_ratio: float):
    try:
        events = history.load_events()
    except FileNotFoundError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    if route:
        events = events[events["route"] == route]
        if events.empty:
            typer.secho(f"no events for route {route}", fg="red")
            raise typer.Exit(1)
    hw = analytics.flag_bunching(analytics.compute_headways(events), bunch_ratio, gap_ratio)
    return events, hw


@app.command("fetch-history")
def fetch_history(
    force: Annotated[bool, typer.Option(help="Re-download even if cached.")] = False,
) -> None:
    """Download the IIIT-Delhi dataset, clean it, write data/processed/events.parquet."""
    zip_path = history.download_history(config.data_dir() / "raw" / "dataset.zip", force=force)
    events, stats = history.load_history(zip_path)
    out = history.save_events(events, config.events_path())
    typer.echo(f"cleaning: {stats}")
    typer.echo(
        f"{len(events):,} events, {events['trip_id'].nunique():,} trips, "
        f"{events['service_day'].nunique()} service days -> {out}"
    )


@app.command()
def analyze(
    route: Annotated[str | None, typer.Option(help="Only this route, e.g. 534.")] = None,
    bunch_ratio: Annotated[
        float, typer.Option(help="Bunched if headway < ratio x stop-hour median.")
    ] = config.BUNCH_RATIO,
    gap_ratio: Annotated[
        float, typer.Option(help="Long gap if headway > ratio x stop-hour median.")
    ] = config.GAP_RATIO,
    top: Annotated[int, typer.Option(help="Rows in the leaderboards.")] = 10,
) -> None:
    """Print headway, bunching and travel-time variability tables."""
    events, hw = _load_headways(route, bunch_ratio, gap_ratio)
    _show("Per route and direction", analytics.route_summary(hw))
    hours = analytics.by_hour(hw)
    _show("Bunching by hour", hours[hours["headways"] >= 100])
    _show(f"Worst {top} stop-hours for bunching", analytics.worst_stop_hours(hw, top))
    _show(f"Least predictable {top} segments", analytics.segment_variability(events, top))


@app.command()
def plot(
    route: str = "534",
    direction: str = "up",
    day: Annotated[
        int | None, typer.Option(help="Service day (month*100+day). Default: a typical day.")
    ] = None,
    start: Annotated[int, typer.Option(help="Start hour.")] = 7,
    end: Annotated[int, typer.Option(help="End hour.")] = 11,
    out: Path = Path("docs/string_diagram.png"),
) -> None:
    """Save a time-distance (string) diagram PNG for one route/direction/day."""
    from .plots import plot_string_diagram

    events, hw = _load_headways(route, config.BUNCH_RATIO, config.GAP_RATIO)
    day = day or analytics.typical_day(hw, route, direction, start, end)
    data = analytics.string_diagram_data(events, hw, route, direction, day)
    path = plot_string_diagram(data, out, start, end)
    typer.echo(f"day {day}: {len(data['trips'])} trips -> {path}")


@app.command("train-eta")
def train_eta(
    test_month: Annotated[int, typer.Option(help="Month held out for testing.")] = 3,
) -> None:
    """Train the ETA model on earlier months, test on the held-out month, save it."""
    from .eta import train_eta as train

    metrics, info = train(history.load_events(), (test_month,), out_dir=config.models_dir())
    typer.echo(f"{info}")
    _show("ETA error by horizon (minutes)", metrics)
    typer.echo(f"\nsaved to {config.models_dir()}/eta_model.joblib")


@app.command()
def poll(
    interval: Annotated[
        int, typer.Option(help=f"Seconds between polls (min {config.MIN_POLL_INTERVAL_S}).")
    ] = 30,
    max_polls: Annotated[int | None, typer.Option(help="Stop after this many polls.")] = None,
) -> None:
    """Poll the live VehiclePositions feed into data/live/positions/."""
    from .live import FeedError, get_api_key
    from .live import poll as run_poll

    try:
        key = get_api_key()
        n = run_poll(key, interval, max_polls)
    except FeedError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    except KeyboardInterrupt:
        typer.echo("stopped")
        return
    typer.echo(f"{n} snapshots written")


@app.command()
def snap(
    gtfs: Annotated[Path, typer.Argument(help="Static GTFS zip or folder from otd.delhi.gov.in.")],
    radius: Annotated[
        float, typer.Option(help="Metres from a stop that count as being at it.")
    ] = config.SNAP_RADIUS_M,
) -> None:
    """Convert polled positions into stop-arrival events (data/live/events.parquet)."""
    from .gtfs_static import read_gtfs, trip_stops
    from .live import read_positions
    from .snap import positions_to_events

    positions = read_positions()
    if positions.empty:
        typer.secho("No positions yet. Run `busrel poll` first.", fg="red")
        raise typer.Exit(1)
    events, stats = positions_to_events(positions, trip_stops(read_gtfs(gtfs)), radius)
    history.save_events(events, config.live_events_path())
    typer.echo(f"{stats} -> {config.live_events_path()}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the dashboard at http://HOST:PORT."""
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    app()
