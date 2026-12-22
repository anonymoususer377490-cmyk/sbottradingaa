#!/usr/bin/env python3
"""Scan US stocks for Qullamaggie-style tight consolidation breakouts.

Default breakout criteria (evaluated per ticker on daily OHLCV bars):
1. Tight consolidation over the prior 5 completed trading days:
   (5D High - 5D Low) / 5D Low * 100 <= MAX_CONSOLIDATION_RANGE_PCT
2. Current price crossing above the prior 5-day high:
   prev_close <= 5D High and current_price > 5D High
3. Volume greater than 2x the prior 20-day average volume:
   current_volume > VOLUME_MULTIPLIER * avg_20d_volume

Environment variables:
    DISCORD_WEBHOOK_URL  Discord webhook URL (required unless --dry-run)
    TICKERS              Optional comma-separated ticker override (e.g. "NVDA,PLTR,AAPL")
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timezone
import logging
import math
import os
import sys
import time
from typing import Iterable
from urllib.parse import quote, urlparse
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TICKERS: list[str] = [
    "AAPL", "ALAB", "AMD", "AMZN", "ANET",
    "APP", "ARM", "ASTS", "AVGO", "AXON",
    "CEG", "COIN", "COST", "CRWD", "DDOG",
    "DUOL", "GEV", "GOOGL", "GS", "HIMS",
    "HOOD", "IONQ", "ISRG", "JPM", "LLY",
    "MELI", "META", "MSFT", "MSTR", "MU",
    "NET", "NFLX", "NOW", "NVDA", "OKLO",
    "PANW", "PLTR", "RDDT", "RKLB", "SHOP",
    "SMCI", "SNOW", "SOFI", "SPOT", "TSLA",
    "TSM", "UBER", "VRT", "VST", "WMT",
]

CONSOLIDATION_DAYS: int = 5
MAX_CONSOLIDATION_RANGE_PCT: float = 6.0
VOLUME_AVG_DAYS: int = 20
VOLUME_MULTIPLIER: float = 2.0

# Optional filters (disabled by default to keep the exact three rules above).
# - USE_PROJECTED_VOLUME: linearly extrapolate intraday cumulative volume to a
#   full 390-minute US regular session (09:30-16:00 America/New_York).
# - REQUIRE_RANGE_CONTRACTION: require the average daily range of the last 5
#   completed bars to be narrower than the prior 20-day average daily range.
# - REQUIRE_ABOVE_20SMA: require current price to be above the 20-day SMA.
USE_PROJECTED_VOLUME: bool = False
REQUIRE_RANGE_CONTRACTION: bool = False
REQUIRE_ABOVE_20SMA: bool = False

DOWNLOAD_PERIOD: str = "3mo"
DOWNLOAD_CHUNK_SIZE: int = 50
DISCORD_TIMEOUT_SECONDS: int = 15
DISCORD_SEND_DELAY_SECONDS: float = 0.5

US_EASTERN = ZoneInfo("America/New_York")
MARKET_OPEN_ET = dt_time(9, 30)
SESSION_MINUTES = 390
MIN_PROJECTION_MINUTES = 30
REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logging.Formatter.converter = time.gmtime
logger = logging.getLogger("breakout_scanner")


@dataclass(frozen=True)
class ScanConfig:
    consolidation_days: int = CONSOLIDATION_DAYS
    max_range_pct: float = MAX_CONSOLIDATION_RANGE_PCT
    volume_avg_days: int = VOLUME_AVG_DAYS
    volume_multiplier: float = VOLUME_MULTIPLIER
    use_projected_volume: bool = USE_PROJECTED_VOLUME
    require_range_contraction: bool = REQUIRE_RANGE_CONTRACTION
    require_above_20sma: bool = REQUIRE_ABOVE_20SMA


@dataclass(frozen=True)
class BreakoutSignal:
    ticker: str
    bar_date: str
    price: float
    prev_close: float
    five_day_high: float
    five_day_low: float
    range_pct: float
    breakout_pct: float
    day_low: float
    lod_distance_pct: float
    current_volume: float
    effective_volume: float
    avg_volume_20d: float
    volume_ratio: float
    projected_volume_used: bool
    adr_20_pct: float
    sma_20: float
    consol_days: int
    vol_avg_days: int


def parse_tickers(raw: str) -> list[str]:
    """Normalize a comma- or whitespace-separated ticker string."""
    tokens = raw.replace(",", " ").split()
    seen: set[str] = set()
    cleaned: list[str] = []
    for token in tokens:
        symbol = token.strip().upper()
        if symbol and symbol not in seen:
            seen.add(symbol)
            cleaned.append(symbol)
    return cleaned


def resolve_tickers(cli_tickers: str | None) -> list[str]:
    if cli_tickers:
        return parse_tickers(cli_tickers)
    env_tickers = os.getenv("TICKERS", "").strip()
    if env_tickers:
        return parse_tickers(env_tickers)
    return list(dict.fromkeys(t.strip().upper() for t in TICKERS if t.strip()))


def chunked(items: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def extract_ticker_frame(data: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    """Safely extract a single ticker's OHLCV DataFrame across yfinance layouts."""
    if data is None or data.empty:
        return None

    if isinstance(data.columns, pd.MultiIndex):
        level0 = data.columns.get_level_values(0)
        level1 = data.columns.get_level_values(1)
        if ticker in level0:
            frame = data[ticker].copy()
        elif ticker in level1:
            frame = data.xs(ticker, axis=1, level=1).copy()
        else:
            return None
    else:
        frame = data.copy()

    if any(col not in frame.columns for col in REQUIRED_COLUMNS):
        return None

    frame = frame.loc[:, list(REQUIRED_COLUMNS)].dropna()
    return frame if not frame.empty else None


def compute_effective_volume(
    current_volume: float,
    bar_date_str: str,
    now_utc: datetime,
    use_projected: bool,
) -> tuple[float, bool]:
    """Return (volume_for_comparison, was_projected)."""
    if not use_projected:
        return current_volume, False

    now_et = now_utc.astimezone(US_EASTERN)
    if now_et.strftime("%Y-%m-%d") != bar_date_str:
        return current_volume, False

    open_et = datetime.combine(now_et.date(), MARKET_OPEN_ET, tzinfo=US_EASTERN)
    elapsed_minutes = (now_et - open_et).total_seconds() / 60.0
    if elapsed_minutes <= 0 or elapsed_minutes >= SESSION_MINUTES:
        return current_volume, False

    clamped_minutes = max(elapsed_minutes, MIN_PROJECTION_MINUTES)
    projected = current_volume * (SESSION_MINUTES / clamped_minutes)
    return projected, True


def evaluate_ticker(
    ticker: str,
    frame: pd.DataFrame,
    config: ScanConfig,
    now_utc: datetime,
) -> BreakoutSignal | None:
    """Return a BreakoutSignal if the latest bar satisfies all breakout rules."""
    min_bars = max(config.consolidation_days, config.volume_avg_days, 20) + 1
    if len(frame) < min_bars:
        return None

    current = frame.iloc[-1]
    consol_window = frame.iloc[-(config.consolidation_days + 1) : -1]
    volume_window = frame.iloc[-(config.volume_avg_days + 1) : -1]

    price = float(current["Close"])
    day_low = float(current["Low"])
    current_volume = float(current["Volume"])
    prev_close = float(consol_window["Close"].iloc[-1])
    five_day_high = float(consol_window["High"].max())
    five_day_low = float(consol_window["Low"].min())
    avg_volume = float(volume_window["Volume"].mean())

    values = (price, day_low, current_volume, prev_close, five_day_high, five_day_low, avg_volume)
    if any(not math.isfinite(v) for v in values):
        return None
    if price <= 0 or five_day_low <= 0 or five_day_high <= 0 or avg_volume <= 0:
        return None

    bar_ts = frame.index[-1]
    bar_date = bar_ts.strftime("%Y-%m-%d") if hasattr(bar_ts, "strftime") else str(bar_ts)[:10]

    # 1. Tight consolidation over the prior N completed trading days.
    range_pct = ((five_day_high - five_day_low) / five_day_low) * 100.0
    if range_pct > config.max_range_pct:
        return None

    # 2. Price crossing above the prior N-day high.
    if not (prev_close <= five_day_high and price > five_day_high):
        return None

    # 3. Volume greater than multiplier x prior M-day average volume.
    effective_volume, projected_used = compute_effective_volume(
        current_volume, bar_date, now_utc, config.use_projected_volume
    )
    volume_ratio = effective_volume / avg_volume
    if volume_ratio <= config.volume_multiplier:
        return None

    # Auxiliary Qullamaggie context & optional filters.
    prior_20 = frame.iloc[-21:-1]
    if (prior_20["Low"] <= 0).any() or (consol_window["Low"] <= 0).any():
        return None
    adr_20_pct = float(((prior_20["High"] / prior_20["Low"]) - 1.0).mean() * 100.0)
    adr_consol_pct = float(
        ((consol_window["High"] / consol_window["Low"]) - 1.0).mean() * 100.0
    )
    sma_20 = float(frame["Close"].iloc[-20:].mean())

    if config.require_range_contraction and adr_consol_pct >= adr_20_pct:
        return None
    if config.require_above_20sma and price <= sma_20:
        return None

    breakout_pct = ((price - five_day_high) / five_day_high) * 100.0
    lod_distance_pct = ((day_low - price) / price) * 100.0

    return BreakoutSignal(
        ticker=ticker,
        bar_date=bar_date,
        price=price,
        prev_close=prev_close,
        five_day_high=five_day_high,
        five_day_low=five_day_low,
        range_pct=range_pct,
        breakout_pct=breakout_pct,
        day_low=day_low,
        lod_distance_pct=lod_distance_pct,
        current_volume=current_volume,
        effective_volume=effective_volume,
        avg_volume_20d=avg_volume,
        volume_ratio=volume_ratio,
        projected_volume_used=projected_used,
        adr_20_pct=adr_20_pct,
        sma_20=sma_20,
        consol_days=config.consolidation_days,
        vol_avg_days=config.volume_avg_days,
    )


def format_volume(value: float) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.0f}K"
    return f"{value:.0f}"


def format_discord_message(signal: BreakoutSignal, scanned_at_utc: datetime) -> str:
    """Render a Discord Markdown message for a breakout match."""
    scanned_str = scanned_at_utc.strftime("%H:%M UTC")
    vol_note = " proj." if signal.projected_volume_used else ""
    tv_url = f"https://www.tradingview.com/chart/?symbol={quote(signal.ticker, safe='')}"

    return "\n".join(
        [
            f"**Breakout Alert: {signal.ticker}**",
            f"Price: **${signal.price:.2f}** (+{signal.breakout_pct:.2f}% above {signal.consol_days}D high)",
            f"{signal.consol_days}D Range: ${signal.five_day_low:.2f} - ${signal.five_day_high:.2f} ({signal.range_pct:.2f}% wide)",
            (
                f"Volume: {format_volume(signal.current_volume)} vs "
                f"{format_volume(signal.avg_volume_20d)} {signal.vol_avg_days}D avg "
                f"(**{signal.volume_ratio:.2f}x{vol_note}**)"
            ),
            f"LOD Stop: ${signal.day_low:.2f} ({signal.lod_distance_pct:.2f}%) | ADR(20): {signal.adr_20_pct:.1f}%",
            f"Bar: {signal.bar_date} | Scanned {scanned_str}",
            f"Chart: <{tv_url}>",
        ]
    )


def send_discord_alert(webhook_url: str, message: str) -> None:
    """POST a JSON payload {"content": "..."} to a Discord webhook without logging its URL."""
    payload = {"content": message[:2000]}

    def _post() -> requests.Response:
        try:
            return requests.post(webhook_url, json=payload, timeout=DISCORD_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            raise RuntimeError(f"Discord webhook request failed: {exc.__class__.__name__}") from None

    response = _post()
    if response.status_code == 429:
        retry_after = 1.0
        try:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("retry_after"), (int, float)):
                retry_after = max(0.2, min(float(body["retry_after"]), 5.0))
        except ValueError:
            pass
        time.sleep(retry_after)
        response = _post()

    if not response.ok:
        detail = f"HTTP {response.status_code}"
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("message"):
                detail = f"{detail}: {body['message']}"
        except ValueError:
            pass
        raise RuntimeError(f"Discord webhook error ({detail})")


def scan_tickers(
    tickers: list[str],
    config: ScanConfig,
    now_utc: datetime,
) -> list[BreakoutSignal]:
    """Download OHLCV data in batches and return matching breakout signals."""
    signals: list[BreakoutSignal] = []

    for batch in chunked(tickers, DOWNLOAD_CHUNK_SIZE):
        try:
            data = yf.download(
                tickers=batch,
                period=DOWNLOAD_PERIOD,
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as exc:
            logger.error("Failed downloading batch starting with %s: %s", batch[0], exc)
            continue

        for ticker in batch:
            try:
                frame = extract_ticker_frame(data, ticker)
                if frame is None:
                    logger.debug("Skipping %s: no valid OHLCV data", ticker)
                    continue
                signal = evaluate_ticker(ticker, frame, config, now_utc)
                if signal is not None:
                    signals.append(signal)
            except Exception as exc:
                logger.warning("Error evaluating %s: %s", ticker, exc)

    signals.sort(key=lambda s: s.volume_ratio, reverse=True)
    return signals


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan US equities for Qullamaggie-style tight consolidation breakouts."
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="Comma-separated list of tickers overriding TICKERS env var and defaults.",
    )
    parser.add_argument(
        "--max-range",
        type=float,
        default=MAX_CONSOLIDATION_RANGE_PCT,
        help=f"Maximum {CONSOLIDATION_DAYS}-day consolidation range %% (default: {MAX_CONSOLIDATION_RANGE_PCT}).",
    )
    parser.add_argument(
        "--vol-mult",
        type=float,
        default=VOLUME_MULTIPLIER,
        help=f"Minimum volume multiple vs {VOLUME_AVG_DAYS}-day average (default: {VOLUME_MULTIPLIER}).",
    )
    parser.add_argument(
        "--projected-volume",
        action="store_true",
        default=USE_PROJECTED_VOLUME,
        help="Project intraday volume to a full 390-minute regular session.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print matched alerts to stdout instead of posting to Discord.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.max_range <= 0 or not math.isfinite(args.max_range):
        logger.error("--max-range must be a positive number.")
        return 2
    if args.vol_mult <= 0 or not math.isfinite(args.vol_mult):
        logger.error("--vol-mult must be a positive number.")
        return 2

    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not args.dry_run:
        if not webhook_url:
            logger.error(
                "Missing required environment variable: DISCORD_WEBHOOK_URL. "
                "Set it or pass --dry-run to print alerts locally."
            )
            return 1
        parsed = urlparse(webhook_url)
        if parsed.scheme not in ("https", "http") or not parsed.netloc:
            logger.error("DISCORD_WEBHOOK_URL must be a valid HTTP(S) URL.")
            return 1

    tickers = resolve_tickers(args.tickers)
    if not tickers:
        logger.error("No tickers provided to scan.")
        return 1

    config = ScanConfig(
        consolidation_days=CONSOLIDATION_DAYS,
        max_range_pct=args.max_range,
        volume_avg_days=VOLUME_AVG_DAYS,
        volume_multiplier=args.vol_mult,
        use_projected_volume=args.projected_volume,
        require_range_contraction=REQUIRE_RANGE_CONTRACTION,
        require_above_20sma=REQUIRE_ABOVE_20SMA,
    )

    now_utc = datetime.now(timezone.utc)
    logger.info(
        "Scanning %d tickers (%dD range <= %.2f%%, close > %dD high, vol > %.2fx %dD avg%s)",
        len(tickers),
        config.consolidation_days,
        config.max_range_pct,
        config.consolidation_days,
        config.volume_multiplier,
        config.volume_avg_days,
        ", projected" if config.use_projected_volume else "",
    )

    signals = scan_tickers(tickers, config, now_utc)
    if not signals:
        logger.info("Scan complete: no breakouts matched.")
        return 0

    logger.info("Scan complete: %d breakout(s) matched.", len(signals))
    failures = 0

    for idx, signal in enumerate(signals):
        message = format_discord_message(signal, now_utc)
        if args.dry_run:
            print(f"\n--- DRY RUN [{signal.ticker}] ---\n{message}")
            continue

        try:
            send_discord_alert(webhook_url, message)
            logger.info("Sent Discord alert for %s (%.2fx vol)", signal.ticker, signal.volume_ratio)
        except RuntimeError as exc:
            failures += 1
            logger.error("Failed to send alert for %s: %s", signal.ticker, exc)

        if idx < len(signals) - 1:
            time.sleep(DISCORD_SEND_DELAY_SECONDS)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
