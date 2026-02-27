"""
DAX (GER40) Opening Range Sweep Strategy - Live Trading Bot
===========================================================
Connects to MetaTrader 5, monitors the market in real-time,
sends Telegram alerts and places orders automatically.

Scheduled tasks:
  08:05  → Opening GAP recap alert
  09:00+ → Sweep signal detection & order placement
  17:45  → Daily account performance report

Usage:
    python live_bot.py

Requirements:
    .env file with MT5_LOGIN, MT5_PASSWORD, MT5_SERVER,
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
"""

import os
import sys
import time
import logging
import threading
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

import requests
import schedule
import MetaTrader5 as mt5
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

SYMBOL       = os.getenv("SYMBOL", "GER40.cash")
MAGIC_NUMBER = int(os.getenv("MAGIC_NUMBER", "202401"))
LOT_SIZE     = float(os.getenv("LOT_SIZE", "0.1"))

TZ_BERLIN = ZoneInfo("Europe/Berlin")
TZ_UTC    = ZoneInfo("UTC")

OR_START_H, OR_START_M = 8, 0
OR_END_H,   OR_END_M   = 9, 0

OR_MIN_SIZE  = 20.0
SWEEP_BUFFER = 2.0
SL_POINTS    = 50.0
RR_RATIO     = 2.0
TP_POINTS    = SL_POINTS * RR_RATIO

# Polling interval while waiting for signal (seconds)
POLL_INTERVAL = 10

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("live_bot.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------

class TelegramBot:
    def __init__(self):
        self.token   = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
        self._base   = f"https://api.telegram.org/bot{self.token}"

    def send(self, text: str) -> bool:
        if not self.token or not self.chat_id:
            log.warning("Telegram not configured – message not sent.")
            return False
        try:
            resp = requests.post(
                f"{self._base}/sendMessage",
                json={"chat_id": self.chat_id, "text": text, "parse_mode": "HTML"},
                timeout=10,
            )
            resp.raise_for_status()
            log.info("Telegram sent: %s", text[:80].replace("\n", " "))
            return True
        except requests.RequestException as exc:
            log.error("Telegram error: %s", exc)
            return False


telegram = TelegramBot()


# ---------------------------------------------------------------------------
# MT5 Connection
# ---------------------------------------------------------------------------

def connect_mt5(retries: int = 3) -> bool:
    login    = os.getenv("MT5_LOGIN")
    password = os.getenv("MT5_PASSWORD")
    server   = os.getenv("MT5_SERVER")

    for attempt in range(1, retries + 1):
        if not mt5.initialize():
            log.error("mt5.initialize() failed (attempt %d): %s", attempt, mt5.last_error())
            if attempt < retries:
                time.sleep(2 ** attempt)
            continue

        if login and password and server:
            if not mt5.login(int(login), password=password, server=server):
                log.error("MT5 login failed (attempt %d): %s", attempt, mt5.last_error())
                mt5.shutdown()
                if attempt < retries:
                    time.sleep(2 ** attempt)
                continue

        log.info("MT5 connected (attempt %d).", attempt)
        return True

    log.critical("Could not connect to MT5 after %d attempts.", retries)
    return False


def ensure_connected() -> bool:
    """Re-connect if the terminal connection was lost."""
    info = mt5.terminal_info()
    if info is None:
        log.warning("MT5 disconnected – attempting reconnect …")
        return connect_mt5()
    return True


# ---------------------------------------------------------------------------
# Market Data Helpers
# ---------------------------------------------------------------------------

def get_latest_bars(symbol: str, timeframe, count: int = 200) -> list:
    bars = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if bars is None or len(bars) == 0:
        log.error("copy_rates_from_pos failed: %s", mt5.last_error())
        return []
    return bars


def bars_to_list(bars) -> list[dict]:
    result = []
    for b in bars:
        dt = datetime.fromtimestamp(b["time"], tz=TZ_UTC).astimezone(TZ_BERLIN)
        result.append({
            "time":  dt,
            "open":  b["open"],
            "high":  b["high"],
            "low":   b["low"],
            "close": b["close"],
        })
    return result


def get_tick(symbol: str) -> mt5.Tick | None:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log.error("symbol_info_tick failed: %s", mt5.last_error())
    return tick


# ---------------------------------------------------------------------------
# Opening Range Computation
# ---------------------------------------------------------------------------

def compute_or_from_bars(bars: list[dict]) -> dict | None:
    """
    Extract the OR (08:00–09:00 Berlin) from a list of bar dicts.
    Returns OR info dict or None.
    """
    or_bars = [
        b for b in bars
        if (b["time"].hour == OR_START_H and b["time"].minute >= OR_START_M)
        or (b["time"].hour > OR_START_H and b["time"].hour < OR_END_H)
    ]
    if not or_bars:
        return None

    or_high = max(b["high"] for b in or_bars)
    or_low  = min(b["low"]  for b in or_bars)
    or_size = or_high - or_low

    if or_size < OR_MIN_SIZE:
        log.info("OR too small: %.1f pts – no trade today.", or_size)
        return None

    return {"high": or_high, "low": or_low, "size": or_size}


# ---------------------------------------------------------------------------
# Gap Alert (08:05)
# ---------------------------------------------------------------------------

def send_gap_alert():
    """Called at 08:05 Berlin – computes and sends the opening GAP recap."""
    if not ensure_connected():
        return

    bars = get_latest_bars(SYMBOL, mt5.TIMEFRAME_M5, count=50)
    if not bars:
        return
    bar_list = bars_to_list(bars)

    # Find yesterday's last close and today's first open
    today = datetime.now(tz=TZ_BERLIN).date()

    today_bars = [b for b in bar_list if b["time"].date() == today]
    prev_bars  = [b for b in bar_list if b["time"].date() < today]

    if not today_bars or not prev_bars:
        log.warning("Insufficient data for GAP calculation.")
        return

    prev_close   = prev_bars[-1]["close"]
    today_open   = today_bars[0]["open"]
    gap_points   = today_open - prev_close
    gap_pct      = gap_points / prev_close * 100
    gap_direction = "⬆️ GAP UP" if gap_points >= 0 else "⬇️ GAP DOWN"

    tick = get_tick(SYMBOL)
    current_bid = tick.bid if tick else today_open

    msg = (
        f"<b>📊 DAX Morning Report – {today.strftime('%d/%m/%Y')}</b>\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"{gap_direction}\n"
        f"Previous Close : <b>{prev_close:.1f}</b>\n"
        f"Today's Open   : <b>{today_open:.1f}</b>\n"
        f"GAP            : <b>{gap_points:+.1f} pts ({gap_pct:+.2f}%)</b>\n"
        f"Current Bid    : <b>{current_bid:.1f}</b>\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"OR window: 08:00 → 09:00 | Min size: {OR_MIN_SIZE} pts"
    )
    telegram.send(msg)
    log.info("GAP alert sent.")


# ---------------------------------------------------------------------------
# Order Execution
# ---------------------------------------------------------------------------

def get_filling_mode(symbol: str) -> int:
    """Return the supported filling mode for the symbol."""
    info = mt5.symbol_info(symbol)
    if info is None:
        return mt5.ORDER_FILLING_IOC

    filling = info.filling_mode
    if filling & mt5.SYMBOL_FILLING_FOK:
        return mt5.ORDER_FILLING_FOK
    if filling & mt5.SYMBOL_FILLING_IOC:
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def place_order(direction: str, entry: float, sl: float, tp: float) -> dict | None:
    """
    Place a market order on MT5.
    direction: 'BUY' or 'SELL'
    Returns the order result dict or None on failure.
    """
    if not ensure_connected():
        return None

    order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
    tick       = get_tick(SYMBOL)
    if tick is None:
        return None

    price         = tick.ask if direction == "BUY" else tick.bid
    filling_mode  = get_filling_mode(SYMBOL)

    request = {
        "action":        mt5.TRADE_ACTION_DEAL,
        "symbol":        SYMBOL,
        "volume":        LOT_SIZE,
        "type":          order_type,
        "price":         price,
        "sl":            sl,
        "tp":            tp,
        "deviation":     20,
        "magic":         MAGIC_NUMBER,
        "comment":       "DAX-OR-Sweep",
        "type_time":     mt5.ORDER_TIME_GTC,
        "type_filling":  filling_mode,
    }

    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        err = result.retcode if result else mt5.last_error()
        log.error("Order failed: %s", err)
        return None

    log.info(
        "Order placed: %s %s @ %.1f | SL %.1f | TP %.1f | ticket #%d",
        direction, SYMBOL, price, sl, tp, result.order,
    )
    return {"ticket": result.order, "price": price, "direction": direction}


# ---------------------------------------------------------------------------
# Signal Alert
# ---------------------------------------------------------------------------

def send_signal_alert(signal: dict, order_result: dict | None):
    """Send Telegram notification when a trade signal is detected."""
    emoji  = "🔴" if signal["type"] == "SELL" else "🟢"
    status = f"✅ Order #{order_result['ticket']}" if order_result else "⚠️ Order NOT placed"

    msg = (
        f"{emoji} <b>DAX OR SWEEP – {signal['type']} SIGNAL</b>\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"Time    : <b>{signal['time'].strftime('%H:%M')}</b>\n"
        f"Entry   : <b>{signal['entry']:.1f}</b>\n"
        f"SL      : <b>{signal['sl']:.1f}</b> (-{SL_POINTS:.0f} pts)\n"
        f"TP      : <b>{signal['tp']:.1f}</b> (+{TP_POINTS:.0f} pts)\n"
        f"OR High : {signal['or_high']:.1f}\n"
        f"OR Low  : {signal['or_low']:.1f}\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"{status}"
    )
    telegram.send(msg)


# ---------------------------------------------------------------------------
# Daily Report (17:45)
# ---------------------------------------------------------------------------

def send_daily_report():
    """Called at 17:45 – sends account P&L summary."""
    if not ensure_connected():
        return

    account = mt5.account_info()
    if account is None:
        log.error("account_info() failed: %s", mt5.last_error())
        return

    today    = datetime.now(tz=TZ_BERLIN)
    day_from = today.replace(hour=0, minute=0, second=0, microsecond=0)

    # Fetch closed deals for today
    deals = mt5.history_deals_get(
        day_from.astimezone(TZ_UTC).replace(tzinfo=None),
        today.astimezone(TZ_UTC).replace(tzinfo=None),
    )
    day_pnl = sum(d.profit for d in deals) if deals else 0.0
    n_deals = len([d for d in deals if d.entry == mt5.DEAL_ENTRY_OUT]) if deals else 0

    balance = account.balance
    equity  = account.equity
    margin  = account.margin
    free_m  = account.margin_free

    pnl_emoji = "🟢" if day_pnl >= 0 else "🔴"

    msg = (
        f"<b>📈 DAX Daily Report – {today.strftime('%d/%m/%Y')}</b>\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"Balance        : <b>{balance:,.2f} {account.currency}</b>\n"
        f"Equity         : <b>{equity:,.2f} {account.currency}</b>\n"
        f"Margin Used    : {margin:,.2f} | Free: {free_m:,.2f}\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"{pnl_emoji} Day P&L : <b>{day_pnl:+,.2f} {account.currency}</b>\n"
        f"Trades Today   : {n_deals}\n"
        f"━━━━━━━━━━━━━━━━━\n"
        f"Magic: {MAGIC_NUMBER} | Symbol: {SYMBOL}"
    )
    telegram.send(msg)
    log.info("Daily report sent. Day P&L: %+.2f", day_pnl)


# ---------------------------------------------------------------------------
# Real-Time Signal Monitor
# ---------------------------------------------------------------------------

class SignalMonitor(threading.Thread):
    """
    Background thread that polls M5 bars from 09:00 onward
    looking for sweep signals until 17:00 or until a signal fires.
    """

    def __init__(self):
        super().__init__(daemon=True, name="SignalMonitor")
        self._stop_event   = threading.Event()
        self.signal_fired  = False
        self.or_info: dict | None = None

    def stop(self):
        self._stop_event.set()

    def _wait_for_or(self):
        """Block until 09:00 Berlin and build OR info."""
        log.info("Waiting for OR window to close (09:00 Berlin) …")
        while not self._stop_event.is_set():
            now = datetime.now(tz=TZ_BERLIN)
            if now.hour >= OR_END_H:
                break
            time.sleep(30)

        bars = get_latest_bars(SYMBOL, mt5.TIMEFRAME_M5, count=200)
        if not bars:
            return
        bar_list = bars_to_list(bars)
        self.or_info = compute_or_from_bars(bar_list)
        if self.or_info:
            log.info(
                "OR computed: High=%.1f Low=%.1f Size=%.1f",
                self.or_info["high"], self.or_info["low"], self.or_info["size"],
            )

    def run(self):
        self._wait_for_or()

        if not self.or_info:
            log.info("No valid OR today – signal monitor exiting.")
            return

        or_high = self.or_info["high"]
        or_low  = self.or_info["low"]
        swept_high = False
        swept_low  = False

        log.info("Signal monitor active. Polling every %ds until 17:00 …", POLL_INTERVAL)

        while not self._stop_event.is_set():
            now = datetime.now(tz=TZ_BERLIN)

            # Stop scanning after 17:00
            if now.hour >= 17:
                log.info("17:00 reached – signal monitor exiting.")
                break

            if not ensure_connected():
                time.sleep(POLL_INTERVAL)
                continue

            bars = get_latest_bars(SYMBOL, mt5.TIMEFRAME_M5, count=5)
            if not bars:
                time.sleep(POLL_INTERVAL)
                continue

            latest = bars_to_list(bars)[-1]

            # Update sweep flags
            if latest["high"] >= or_high + SWEEP_BUFFER:
                if not swept_high:
                    log.info("High swept at %.1f (OR High: %.1f)", latest["high"], or_high)
                swept_high = True
            if latest["low"] <= or_low - SWEEP_BUFFER:
                if not swept_low:
                    log.info("Low swept at %.1f (OR Low: %.1f)", latest["low"], or_low)
                swept_low = True

            # Check for confirmed signal (close back inside OR)
            close = latest["close"]

            if swept_high and (or_low <= close <= or_high):
                self._fire_signal("SELL", latest, or_high, or_low)
                return

            if swept_low and (or_low <= close <= or_high):
                self._fire_signal("BUY", latest, or_high, or_low)
                return

            time.sleep(POLL_INTERVAL)

    def _fire_signal(self, direction: str, bar: dict, or_high: float, or_low: float):
        entry = bar["close"]
        if direction == "SELL":
            sl = entry + SL_POINTS
            tp = entry - TP_POINTS
        else:
            sl = entry - SL_POINTS
            tp = entry + TP_POINTS

        signal = {
            "type":     direction,
            "time":     bar["time"],
            "entry":    entry,
            "sl":       sl,
            "tp":       tp,
            "or_high":  or_high,
            "or_low":   or_low,
        }

        log.info(
            "SIGNAL: %s @ %.1f | SL %.1f | TP %.1f",
            direction, entry, sl, tp,
        )

        order_result = place_order(direction, entry, sl, tp)
        send_signal_alert(signal, order_result)
        self.signal_fired = True


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

def schedule_jobs():
    """Register all daily scheduled tasks."""
    schedule.every().day.at("08:05").do(send_gap_alert)
    schedule.every().day.at("17:45").do(send_daily_report)
    log.info("Scheduled: GAP alert @ 08:05, Daily report @ 17:45 (Berlin).")


def run_scheduler():
    """Run the schedule loop in a background thread."""
    def _loop():
        while True:
            schedule.run_pending()
            time.sleep(1)

    t = threading.Thread(target=_loop, daemon=True, name="Scheduler")
    t.start()
    return t


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    log.info("=" * 60)
    log.info("DAX OR Sweep Bot starting …  Symbol=%s  Magic=%d", SYMBOL, MAGIC_NUMBER)
    log.info("=" * 60)

    if not connect_mt5():
        sys.exit(1)

    telegram.send(
        f"🤖 <b>DAX OR Sweep Bot started</b>\n"
        f"Symbol: {SYMBOL} | Magic: {MAGIC_NUMBER} | Lot: {LOT_SIZE}\n"
        f"{datetime.now(tz=TZ_BERLIN).strftime('%Y-%m-%d %H:%M')} (Berlin)"
    )

    schedule_jobs()
    run_scheduler()

    monitor: SignalMonitor | None = None

    try:
        while True:
            now = datetime.now(tz=TZ_BERLIN)

            # Start a fresh monitor each trading day at 07:55 (before OR)
            if now.weekday() < 5:  # Mon–Fri only
                if now.hour == 7 and now.minute == 55:
                    if monitor is None or not monitor.is_alive():
                        log.info("Starting signal monitor for %s …", now.date())
                        monitor = SignalMonitor()
                        monitor.start()

                # Stop monitor at end of day
                if now.hour >= 17 and monitor is not None and monitor.is_alive():
                    monitor.stop()
                    monitor = None

            time.sleep(30)

    except KeyboardInterrupt:
        log.info("Bot stopped by user.")
        if monitor:
            monitor.stop()
        mt5.shutdown()
        telegram.send("🛑 <b>DAX OR Sweep Bot stopped.</b>")


if __name__ == "__main__":
    main()
