#!/usr/bin/env python3
"""
Download daily OHLC for SSE ETF 588000 (华夏科创50ETF) and compute limit prices.

涨跌停幅度: ±20%
价格最小变动单位: 0.001 元 (上交所 ETF)
涨跌停价 = 前收盘价 × (1 ± 20%)，四舍五入到 0.001
"""

from __future__ import annotations

import argparse
import json
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

SYMBOL = "588000"
MARKET_PREFIX = "sh"  # 上交所
LIMIT_RATE = Decimal("0.20")
PRICE_TICK = Decimal("0.001")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
}


def round_to_tick(price: float | Decimal, tick: Decimal = PRICE_TICK) -> Decimal:
    """Round to exchange tick using ROUND_HALF_UP (四舍五入)."""
    value = Decimal(str(price))
    units = (value / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return units * tick


def calc_limit_prices(prev_close: float, limit_rate: Decimal = LIMIT_RATE) -> tuple[Decimal, Decimal]:
    prev = Decimal(str(prev_close))
    limit_up = round_to_tick(prev * (Decimal("1") + limit_rate))
    limit_down = round_to_tick(prev * (Decimal("1") - limit_rate))
    return limit_up, limit_down


def _normalize_kline_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(
        columns={
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "涨跌幅": "pct_chg",
        }
    )
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def download_from_akshare(
    symbol: str,
    start_date: str,
    end_date: str,
    retries: int = 3,
) -> pd.DataFrame:
    """Eastmoney via AKShare (不复权，用于涨跌停计算)."""
    import akshare as ak

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            df = ak.fund_etf_hist_em(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="",  # 不复权
            )
            if df is not None and not df.empty:
                return _normalize_kline_df(df)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"AKShare download failed after {retries} attempts: {last_err}")


def download_from_tencent(
    symbol: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Tencent finance API fallback (不复权 day 序列).
    URL param: sh588000,day,YYYY-MM-DD,YYYY-MM-DD,640,
    """
    start = f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:8]}"
    end = f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:8]}"
    param = f"{MARKET_PREFIX}{symbol},day,{start},{end},640,"
    url = (
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        f"?param={quote(param, safe=',')}"
    )
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"Tencent API error: {payload}")

    key = f"{MARKET_PREFIX}{symbol}"
    rows = payload.get("data", {}).get(key, {}).get("day")
    if not rows:
        raise RuntimeError(f"No Tencent data for {key}")

    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    return _normalize_kline_df(df)


def download_daily_kline(
    symbol: str = SYMBOL,
    start_date: str = "20201101",
    end_date: str | None = None,
    source: str = "auto",
) -> tuple[pd.DataFrame, str]:
    if end_date is None:
        end_date = pd.Timestamp.today().strftime("%Y%m%d")

    errors: list[str] = []
    if source in ("auto", "akshare"):
        try:
            return download_from_akshare(symbol, start_date, end_date), "akshare"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"akshare: {exc}")

    if source in ("auto", "tencent"):
        try:
            return download_from_tencent(symbol, start_date, end_date), "tencent"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tencent: {exc}")

    raise RuntimeError("All data sources failed:\n" + "\n".join(errors))


def add_limit_price_columns(df: pd.DataFrame, limit_rate: Decimal = LIMIT_RATE) -> pd.DataFrame:
    out = df.copy()
    out["prev_close"] = out["close"].shift(1)

    limit_up_list: list[float | None] = []
    limit_down_list: list[float | None] = []

    for prev in out["prev_close"]:
        if pd.isna(prev):
            limit_up_list.append(None)
            limit_down_list.append(None)
            continue
        up, down = calc_limit_prices(float(prev), limit_rate)
        limit_up_list.append(float(up))
        limit_down_list.append(float(down))

    out["limit_up"] = limit_up_list
    out["limit_down"] = limit_down_list
    out["limit_rate"] = float(limit_rate)
    out["hit_limit_up"] = out["high"] >= out["limit_up"]
    out["hit_limit_down"] = out["low"] <= out["limit_down"]
    return out


def print_today_summary(df: pd.DataFrame, symbol: str = SYMBOL) -> None:
    latest = df.iloc[-1]
    prev_close = latest["prev_close"]
    if pd.isna(prev_close):
        print(f"\n[{symbol}] Latest row has no previous close (first listing day).")
        return

    up, down = calc_limit_prices(float(prev_close))
    print("\n" + "=" * 60)
    print(f"ETF {symbol} — 当日涨跌停价 (±{LIMIT_RATE * 100:.0f}%)")
    print("=" * 60)
    print(f"  交易日期:     {latest['date'].strftime('%Y-%m-%d')}")
    print(f"  前收盘价:     {float(prev_close):.3f}")
    print(f"  涨停价:       {float(up):.3f}")
    print(f"  跌停价:       {float(down):.3f}")
    print(
        f"  实际行情:     开={latest['open']:.3f} 高={latest['high']:.3f} "
        f"低={latest['low']:.3f} 收={latest['close']:.3f}"
    )
    if bool(latest["hit_limit_up"]):
        print("  提示: 当日最高价触及涨停价")
    if bool(latest["hit_limit_down"]):
        print("  提示: 当日最低价触及跌停价")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 588000 日K并计算 ±20% 涨跌停价")
    parser.add_argument("--symbol", default=SYMBOL, help="ETF 代码，默认 588000")
    parser.add_argument("--start", default="20201101", help="开始日期 YYYYMMDD")
    parser.add_argument("--end", default=None, help="结束日期 YYYYMMDD，默认今天")
    parser.add_argument(
        "--source",
        choices=["auto", "akshare", "tencent"],
        default="auto",
        help="数据源：auto 优先 AKShare，失败则用腾讯",
    )
    parser.add_argument("--output", default="output/etf_588000_daily_limit.csv")
    parser.add_argument("--show-tail", type=int, default=5)
    args = parser.parse_args()

    print(f"Downloading {args.symbol} daily K-line (source={args.source})...")
    df, used_source = download_daily_kline(args.symbol, args.start, args.end, args.source)
    print(f"Downloaded {len(df)} rows via {used_source}")

    df = add_limit_price_columns(df)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved -> {output_path.resolve()}")

    print_today_summary(df, args.symbol)

    cols = ["date", "open", "high", "low", "close", "prev_close", "limit_up", "limit_down"]
    if "pct_chg" in df.columns:
        cols.append("pct_chg")
    print(f"\n最近 {args.show_tail} 个交易日:")
    tail = df[cols].tail(args.show_tail).copy()
    tail["date"] = tail["date"].dt.strftime("%Y-%m-%d")
    print(tail.to_string(index=False))


if __name__ == "__main__":
    main()
