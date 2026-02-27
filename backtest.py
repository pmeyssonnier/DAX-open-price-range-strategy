"""
DAX (GER40) Opening Range Sweep Strategy - Backtester & Visualizer
===================================================================
Fetches 3 months of M5 data from MetaTrader 5, detects OR sweeps,
simulates trades candle-by-candle and produces per-trade PNG charts
plus a consolidated CSV results file.

Usage:
    python backtest.py
"""

import os
import sys
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
import MetaTrader5 as mt5
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

SYMBOL          = os.getenv("SYMBOL", "GER40.cash")
MAGIC_NUMBER    = int(os.getenv("MAGIC_NUMBER", "202401"))
TZ_BERLIN       = ZoneInfo("Europe/Berlin")
TZ_UTC          = ZoneInfo("UTC")

# OR session window (Berlin time)
OR_START_H, OR_START_M = 8, 0
OR_END_H,   OR_END_M   = 9, 0

# Strategy parameters
OR_MIN_SIZE   = 20.0   # minimum OR range in points
SWEEP_BUFFER  = 2.0    # minimum sweep distance beyond OR boundary
SL_POINTS     = 50.0   # fixed stop-loss in points
RR_RATIO      = 2.0    # risk/reward → TP = SL * RR
TP_POINTS     = SL_POINTS * RR_RATIO  # 100 points

# Chart window (Berlin time)
CHART_START_H = 7
CHART_END_H   = 17

OUTPUT_DIR    = "charts"
CSV_FILENAME  = "backtest_results.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MT5 Helpers
# ---------------------------------------------------------------------------

def connect_mt5() -> bool:
    """Initialize and log into MT5. Returns True on success."""
    login    = os.getenv("MT5_LOGIN")
    password = os.getenv("MT5_PASSWORD")
    server   = os.getenv("MT5_SERVER")

    if not mt5.initialize():
        log.error("mt5.initialize() failed: %s", mt5.last_error())
        return False

    if login and password and server:
        ok = mt5.login(int(login), password=password, server=server)
        if not ok:
            log.error("MT5 login failed: %s", mt5.last_error())
            mt5.shutdown()
            return False
        log.info("MT5 logged in as %s on %s", login, server)
    else:
        log.info("MT5 initialized without explicit login (using terminal session).")
    return True


def fetch_rates(symbol: str, timeframe, date_from: datetime, date_to: datetime) -> pd.DataFrame:
    """
    Retrieve OHLCV bars from MT5 and return a DataFrame indexed by
    timezone-aware Berlin datetimes.
    """
    rates = mt5.copy_rates_range(symbol, timeframe, date_from, date_to)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No data returned for {symbol}. Error: {mt5.last_error()}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df["time"] = df["time"].dt.tz_convert(TZ_BERLIN)
    df.set_index("time", inplace=True)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    return df[["open", "high", "low", "close", "volume"]]


# ---------------------------------------------------------------------------
# Strategy Logic
# ---------------------------------------------------------------------------

def compute_or(day_df: pd.DataFrame) -> dict | None:
    """
    Compute the Opening Range (08:00–09:00 Berlin) for a single trading day.
    Returns None if OR is too small or no bars found.
    """
    or_mask = (
        (day_df.index.hour > OR_START_H) |
        ((day_df.index.hour == OR_START_H) & (day_df.index.minute >= OR_START_M))
    ) & (
        (day_df.index.hour < OR_END_H) |
        ((day_df.index.hour == OR_END_H) & (day_df.index.minute == OR_END_M))
    )
    or_df = day_df[or_mask]
    if or_df.empty:
        return None

    or_high = or_df["high"].max()
    or_low  = or_df["low"].min()
    or_size = or_high - or_low

    if or_size < OR_MIN_SIZE:
        log.debug("OR too small (%.1f pts) on %s – skipped.", or_size, day_df.index[0].date())
        return None

    return {
        "high": or_high,
        "low":  or_low,
        "size": or_size,
        "end_time": or_df.index[-1],
    }


def detect_signal(post_or_df: pd.DataFrame, or_info: dict) -> dict | None:
    """
    Scan candles after the OR for a sweep signal.
    A signal is detected when:
      - A wick breaches OR boundary by >= SWEEP_BUFFER, AND
      - The candle CLOSES back inside the OR.

    Only the FIRST valid signal of the day is returned.
    """
    or_high = or_info["high"]
    or_low  = or_info["low"]

    swept_high = False  # a previous candle has already swept the high
    swept_low  = False  # a previous candle has already swept the low

    for ts, row in post_or_df.iterrows():
        # Check for sell sweep: wick above OR high
        if row["high"] >= or_high + SWEEP_BUFFER:
            swept_high = True

        # Check for buy sweep: wick below OR low
        if row["low"] <= or_low - SWEEP_BUFFER:
            swept_low = True

        # SELL signal: candle closes back inside OR after high sweep
        if swept_high and (or_low <= row["close"] <= or_high):
            entry = row["close"]
            sl    = entry + SL_POINTS
            tp    = entry - TP_POINTS
            return {
                "type":       "SELL",
                "time":       ts,
                "entry":      entry,
                "sl":         sl,
                "tp":         tp,
                "or_high":    or_high,
                "or_low":     or_low,
            }

        # BUY signal: candle closes back inside OR after low sweep
        if swept_low and (or_low <= row["close"] <= or_high):
            entry = row["close"]
            sl    = entry - SL_POINTS
            tp    = entry + TP_POINTS
            return {
                "type":       "BUY",
                "time":       ts,
                "entry":      entry,
                "sl":         sl,
                "tp":         tp,
                "or_high":    or_high,
                "or_low":     or_low,
            }

    return None


def simulate_trade(signal: dict, after_signal_df: pd.DataFrame) -> dict:
    """
    Walk forward candle-by-candle after the signal entry.
    Returns outcome dict with pnl and whether TP/SL/EOD was hit.
    """
    entry     = signal["entry"]
    sl        = signal["sl"]
    tp        = signal["tp"]
    direction = signal["type"]

    for ts, row in after_signal_df.iterrows():
        if direction == "SELL":
            # Check SL first (adverse move)
            if row["high"] >= sl:
                return {"outcome": "SL", "exit_price": sl, "pnl": -SL_POINTS, "exit_time": ts}
            if row["low"] <= tp:
                return {"outcome": "TP", "exit_price": tp, "pnl": TP_POINTS, "exit_time": ts}
        else:  # BUY
            if row["low"] <= sl:
                return {"outcome": "SL", "exit_price": sl, "pnl": -SL_POINTS, "exit_time": ts}
            if row["high"] >= tp:
                return {"outcome": "TP", "exit_price": tp, "pnl": TP_POINTS, "exit_time": ts}

    # End of session without hitting TP or SL
    last_close = after_signal_df.iloc[-1]["close"] if not after_signal_df.empty else entry
    pnl = (entry - last_close) if direction == "SELL" else (last_close - entry)
    return {"outcome": "EOD", "exit_price": last_close, "pnl": pnl, "exit_time": after_signal_df.index[-1]}


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_trade(day_df: pd.DataFrame, signal: dict, trade_result: dict, cumul_pnl: float) -> str:
    """
    Generate and save a chart for a single trade.
    Time window: 07:00–17:00 Berlin.
    Returns the saved file path.
    """
    # Filter display window
    chart_mask = (day_df.index.hour >= CHART_START_H) & (day_df.index.hour < CHART_END_H)
    plot_df = day_df[chart_mask].copy()

    if plot_df.empty:
        return ""

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()

    # Candlestick rendering (manual)
    for ts, row in plot_df.iterrows():
        ts_num = mdates.date2num(ts.to_pydatetime())
        color  = "#26a69a" if row["close"] >= row["open"] else "#ef5350"
        width  = 0.003  # bar width in date units
        # Body
        body_bottom = min(row["open"], row["close"])
        body_height = abs(row["close"] - row["open"]) or 0.1
        ax.bar(ts_num, body_height, width=width, bottom=body_bottom,
               color=color, edgecolor=color, linewidth=0.5)
        # Wicks
        ax.plot([ts_num, ts_num], [row["low"], row["high"]],
                color=color, linewidth=0.8)

    or_high   = signal["or_high"]
    or_low    = signal["or_low"]
    entry     = signal["entry"]
    sl        = signal["sl"]
    tp        = signal["tp"]
    sig_ts    = mdates.date2num(signal["time"].to_pydatetime())
    x_start   = mdates.date2num(plot_df.index[0].to_pydatetime())
    x_end     = mdates.date2num(plot_df.index[-1].to_pydatetime())

    # OR zone shading
    ax.axhspan(or_low, or_high, alpha=0.08, color="steelblue", label="OR Zone")
    ax.axhline(or_high, color="steelblue", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(or_low,  color="steelblue", linestyle="--", linewidth=0.8, alpha=0.6)

    # Trade levels
    ax.hlines(entry, x_start, x_end, colors="black",  linewidths=1.2, label=f"Entry {entry:.1f}")
    ax.hlines(sl,    x_start, x_end, colors="red",    linewidths=1.0, linestyles="dashed", label=f"SL {sl:.1f}")
    ax.hlines(tp,    x_start, x_end, colors="green",  linewidths=1.0, linestyles="dashed", label=f"TP {tp:.1f}")

    # Entry signal marker
    if signal["type"] == "SELL":
        ax.plot(sig_ts, entry, marker="v", color="red",   markersize=12, zorder=5, label="SELL Signal")
    else:
        ax.plot(sig_ts, entry, marker="^", color="green", markersize=12, zorder=5, label="BUY Signal")

    # Exit marker
    exit_ts  = mdates.date2num(trade_result["exit_time"].to_pydatetime())
    exit_col = "green" if trade_result["outcome"] == "TP" else ("red" if trade_result["outcome"] == "SL" else "orange")
    ax.axvline(exit_ts, color=exit_col, linestyle=":", linewidth=1.2, alpha=0.7)

    # Axes formatting
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TZ_BERLIN))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1, tz=TZ_BERLIN))
    ax.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=[15, 30, 45], tz=TZ_BERLIN))
    plt.xticks(rotation=45, ha="right")

    # Title & labels
    trade_date = signal["time"].strftime("%Y-%m-%d")
    pnl        = trade_result["pnl"]
    outcome    = trade_result["outcome"]
    pnl_color  = "green" if pnl > 0 else "red"

    ax.set_title(
        f"DAX OR Sweep — {trade_date}  |  {signal['type']}  |  "
        f"Outcome: {outcome}  |  P&L: {pnl:+.1f} pts  |  Cumul: {cumul_pnl:+.1f} pts",
        fontsize=11, color=pnl_color, fontweight="bold"
    )
    ax.set_xlabel("Time (Berlin)", fontsize=9)
    ax.set_ylabel("Price (pts)", fontsize=9)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.7)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.grid(axis="x", linestyle=":", alpha=0.2)

    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename = signal["time"].strftime("%Y%m%d%H%M%S") + ".png"
    filepath = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(filepath, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Chart saved: %s", filepath)
    return filepath


# ---------------------------------------------------------------------------
# Main Backtest Runner
# ---------------------------------------------------------------------------

def run_backtest():
    if not connect_mt5():
        sys.exit(1)

    # Date range: last 3 months
    now       = datetime.now(tz=TZ_UTC)
    date_from = now - timedelta(days=90)
    date_to   = now

    log.info("Fetching M5 data for %s from %s to %s …", SYMBOL, date_from.date(), date_to.date())
    try:
        df = fetch_rates(SYMBOL, mt5.TIMEFRAME_M5, date_from, date_to)
    except RuntimeError as exc:
        log.error("Data fetch failed: %s", exc)
        mt5.shutdown()
        sys.exit(1)

    mt5.shutdown()
    log.info("Fetched %d bars.", len(df))

    # Group by trading date (Berlin calendar day)
    df["date"] = df.index.date
    results = []
    cumul_pnl = 0.0

    for trade_date, day_df in df.groupby("date"):
        day_df = day_df.sort_index()

        # Skip weekends
        if day_df.index[0].weekday() >= 5:
            continue

        # Compute OR
        or_info = compute_or(day_df)
        if or_info is None:
            continue

        # Post-OR data (09:00 onwards, up to 17:00)
        post_or_mask = (
            (day_df.index > or_info["end_time"]) &
            (day_df.index.hour < 17)
        )
        post_or_df = day_df[post_or_mask]
        if post_or_df.empty:
            continue

        # Detect signal
        signal = detect_signal(post_or_df, or_info)
        if signal is None:
            continue

        # Simulate trade (candles after signal entry, up to 17:00)
        after_signal_mask = (day_df.index > signal["time"]) & (day_df.index.hour < 17)
        after_signal_df   = day_df[after_signal_mask]
        if after_signal_df.empty:
            continue

        trade_result = simulate_trade(signal, after_signal_df)
        cumul_pnl   += trade_result["pnl"]

        log.info(
            "%s | %s | Entry %.1f | SL %.1f | TP %.1f | %s | P&L: %+.1f | Cumul: %+.1f",
            trade_date, signal["type"], signal["entry"],
            signal["sl"], signal["tp"],
            trade_result["outcome"], trade_result["pnl"], cumul_pnl,
        )

        # Plot
        plot_trade(day_df, signal, trade_result, cumul_pnl)

        results.append({
            "datetime":  signal["time"].strftime("%Y-%m-%d %H:%M:%S"),
            "type":      signal["type"],
            "entry":     round(signal["entry"], 1),
            "sl":        round(signal["sl"], 1),
            "tp":        round(signal["tp"], 1),
            "outcome":   trade_result["outcome"],
            "pnl":       round(trade_result["pnl"], 1),
            "cumul_pnl": round(cumul_pnl, 1),
        })

    # Save CSV
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(CSV_FILENAME, index=False)
        log.info("Results saved to %s (%d trades).", CSV_FILENAME, len(results))

        wins  = sum(1 for r in results if r["pnl"] > 0)
        total = len(results)
        log.info(
            "Summary: %d trades | %d wins (%.1f%%) | Final P&L: %+.1f pts",
            total, wins, 100 * wins / total if total else 0, cumul_pnl,
        )
    else:
        log.warning("No trades found in the selected period.")


if __name__ == "__main__":
    run_backtest()
