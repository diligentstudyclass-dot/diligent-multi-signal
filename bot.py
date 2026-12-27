import time
import uuid
from datetime import datetime, timezone
import requests
import pandas as pd
import numpy as np

NTFY_TOPIC = "diligent_studio"

def is_gold_market_open():
    now = datetime.now(timezone.utc)
    wd, hr = now.weekday(), now.hour
    if wd == 5 or (wd == 4 and hr >= 22) or (wd == 6 and hr < 22):
        return False
    return True

def fetch_klines(binance_symbol, interval, limit=60):
    endpoints = [
        f"https://data-api.binance.vision/api/v3/klines?symbol={binance_symbol}&interval={interval}&limit={limit}",
        f"https://api1.binance.com/api/v3/klines?symbol={binance_symbol}&interval={interval}&limit={limit}",
        f"https://api.binance.com/api/v3/klines?symbol={binance_symbol}&interval={interval}&limit={limit}"
    ]
    last_err = None
    for url in endpoints:
        try:
            res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if res.status_code == 200:
                df = pd.DataFrame(res.json(), columns=[
                    'time', 'open', 'high', 'low', 'close', 'volume',
                    'close_time', 'qav', 'trades', 'taker_base', 'taker_quote', 'ignore'
                ])
                for col in ['open', 'high', 'low', 'close']:
                    df[col] = df[col].astype(float)
                return df
            last_err = f"HTTP {res.status_code}: {res.text[:120]}"
        except Exception as e:
            last_err = str(e)
    raise RuntimeError(f"All Binance endpoints failed: {last_err}")

def calc_indicators(df):
    df['ema_9'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    tr = np.maximum(
        df['high'] - df['low'],
        np.maximum(abs(df['high'] - df['close'].shift()), abs(df['low'] - df['close'].shift()))
    )
    df['atr'] = tr.rolling(14).mean()
    return df

def scan_stream(display_pair, binance_symbol, interval, pip_mult):
    df = calc_indicators(fetch_klines(binance_symbol, interval, 60))
    live = df.iloc[-1]   # Current live forming candle
    last = df.iloc[-2]   # Most recently closed candle
    prev = df.iloc[-3]
    curr_price = float(live['close'])
    atr = round(last['atr'], 2)
    rsi = round(last['rsi'], 1)
    signals = []

    if last['ema_9'] > last['ema_21']:
        # BUY STOP: tight breakout just 0.05 ATR above current price/recent high so momentum fills it cleanly
        if last['close'] > prev['high'] and 48 < rsi < 75:
            entry = round(max(curr_price, last['high']) + (atr * 0.05), 2)
            sl = round(entry - (atr * 1.2), 2)
            tp1 = round(entry + (atr * 1.2), 2)
            tp2 = round(entry + (atr * 2.2), 2)
            pips1 = round((tp1 - entry) * pip_mult, 1)
            pips2 = round((tp2 - entry) * pip_mult, 1)
            signals.append(("BUY STOP", entry, sl, tp1, tp2, pips1, pips2))

        # BUY LIMIT: only place when price is already pulling back near EMA 9 (within 0.6 ATR of current price)
        pullback_buy = round(last['ema_9'], 2)
        if rsi > 42 and 0 < (curr_price - pullback_buy) <= (atr * 0.6):
            entry = pullback_buy
            sl = round(entry - (atr * 1.1), 2)
            tp1 = round(entry + (atr * 1.1), 2)
            tp2 = round(entry + (atr * 2.0), 2)
            pips1 = round((tp1 - entry) * pip_mult, 1)
            pips2 = round((tp2 - entry) * pip_mult, 1)
            signals.append(("BUY LIMIT", entry, sl, tp1, tp2, pips1, pips2))

    elif last['ema_9'] < last['ema_21']:
        # SELL STOP: tight breakdown just 0.05 ATR below current price/recent low
        if last['close'] < prev['low'] and 25 < rsi < 52:
            entry = round(min(curr_price, last['low']) - (atr * 0.05), 2)
            sl = round(entry + (atr * 1.2), 2)
            tp1 = round(entry - (atr * 1.2), 2)
            tp2 = round(entry - (atr * 2.2), 2)
            pips1 = round((entry - tp1) * pip_mult, 1)
            pips2 = round((entry - tp2) * pip_mult, 1)
            signals.append(("SELL STOP", entry, sl, tp1, tp2, pips1, pips2))

        # SELL LIMIT: only place when price is already rallying near EMA 9 (within 0.6 ATR of current price)
        pullback_sell = round(last['ema_9'], 2)
        if rsi < 58 and 0 < (pullback_sell - curr_price) <= (atr * 0.6):
            entry = pullback_sell
            sl = round(entry + (atr * 1.1), 2)
            tp1 = round(entry - (atr * 1.1), 2)
            tp2 = round(entry - (atr * 2.0), 2)
            pips1 = round((entry - tp1) * pip_mult, 1)
            pips2 = round((entry - tp2) * pip_mult, 1)
            signals.append(("SELL LIMIT", entry, sl, tp1, tp2, pips1, pips2))

    for order_type, entry, sl, tp1, tp2, pips1, pips2 in signals:
        sig_id = uuid.uuid4().hex[:6].upper()
        created_ms = int(time.time() * 1000)
        payload = (
            f"ID:{sig_id}\n"
            f"PAIR:{display_pair}\n"
            f"TF:{interval.upper()}\n"
            f"TYPE:{order_type}\n"
            f"ENTRY:{entry}\n"
            f"SL:{sl}\n"
            f"TP1:{tp1}\n"
            f"TP2:{tp2}\n"
            f"PIPS1:{pips1}\n"
            f"PIPS2:{pips2}\n"
            f"TS:{created_ms}"
        )
        requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=payload.encode('utf-8'),
            headers={"Title": f"[{display_pair} {interval.upper()}] {order_type} @ {entry}", "Priority": "high"},
            timeout=15
        )
        time.sleep(0.4)

def run_all_streams():
    for tf in ["1m", "5m", "15m"]:
        scan_stream("BTCUSD", "BTCUSDT", tf, pip_mult=1.0)

    if is_gold_market_open():
        for tf in ["5m", "15m"]:
            scan_stream("XAUUSD", "PAXGUSDT", tf, pip_mult=10.0)

if __name__ == "__main__":
    run_all_streams()
