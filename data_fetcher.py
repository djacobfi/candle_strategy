"""
Binance Data Fetcher - Fetches historical and live candle data
"""

import pandas as pd
import requests
import time
from datetime import datetime, timedelta
import os
from typing import Optional, List
import pytz

BASE_URL = "https://api.binance.com/api/v3/klines"
SYMBOLS = {
    'btc': 'BTCUSDT',
    'eth': 'ETHUSDT',
    'xrp': 'XRPUSDT'
}
INTERVALS = {
    '1m': '1m',
    '5m': '5m',
    '15m': '15m',
    '1h': '1h'
}

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def get_candle_status(open_price: float, close_price: float) -> str:
    """Determine if candle is bullish or bearish"""
    if close_price > open_price:
        return "BULLISH"
    elif close_price < open_price:
        return "BEARISH"
    return "NEUTRAL"

def fetch_klines(symbol: str, interval: str, start_time: int, end_time: int, limit: int = 1000) -> List:
    """Fetch klines from Binance API"""
    params = {
        'symbol': symbol,
        'interval': interval,
        'startTime': start_time,
        'endTime': end_time,
        'limit': limit
    }

    try:
        response = requests.get(BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
        return []

def klines_to_dataframe(klines: List, timezone_str: str = 'America/New_York') -> pd.DataFrame:
    """Convert Binance klines to DataFrame"""
    if not klines:
        return pd.DataFrame()

    ny_tz = pytz.timezone(timezone_str)
    utc_tz = pytz.UTC

    data = []
    for k in klines:
        open_time_utc = datetime.utcfromtimestamp(k[0] / 1000).replace(tzinfo=utc_tz)
        open_time_ny = open_time_utc.astimezone(ny_tz)

        open_price = float(k[1])
        high_price = float(k[2])
        low_price = float(k[3])
        close_price = float(k[4])
        volume = float(k[5])
        trade_count = int(k[8])

        price_change = close_price - open_price
        price_change_pct = (price_change / open_price) * 100 if open_price != 0 else 0

        # Determine timezone abbreviation
        tz_abbr = open_time_ny.strftime('%Z')

        data.append({
            'date_ny': open_time_ny.strftime('%Y-%m-%d'),
            'time_ny': open_time_ny.strftime('%H:%M'),
            'datetime_ny': f"{open_time_ny.strftime('%Y-%m-%d %H:%M:%S')} {tz_abbr}",
            'datetime_utc': open_time_utc.strftime('%Y-%m-%d %H:%M:%S UTC'),
            'open': open_price,
            'high': high_price,
            'low': low_price,
            'close': close_price,
            'volume': volume,
            'trade_count': trade_count,
            'candle_status': get_candle_status(open_price, close_price),
            'price_change': round(price_change, 2),
            'price_change_pct': round(price_change_pct, 4)
        })

    return pd.DataFrame(data)

def fetch_historical_data(symbol: str, interval: str, years: int = 4, progress_callback=None) -> pd.DataFrame:
    """
    Fetch historical data for specified number of years

    Args:
        symbol: Trading pair (e.g., 'BTCUSDT')
        interval: Candle interval ('1m', '5m', '15m', '1h')
        years: Number of years of historical data
        progress_callback: Optional callback for progress updates

    Returns:
        DataFrame with all historical candles
    """
    end_time = int(datetime.now().timestamp() * 1000)
    start_time = int((datetime.now() - timedelta(days=years * 365)).timestamp() * 1000)

    all_data = []
    current_start = start_time

    # Estimate total batches for progress
    interval_ms = {
        '1m': 60 * 1000,
        '5m': 5 * 60 * 1000,
        '15m': 15 * 60 * 1000,
        '1h': 60 * 60 * 1000
    }

    total_candles = (end_time - start_time) // interval_ms[interval]
    batches_needed = total_candles // 1000 + 1
    batch_count = 0

    print(f"Fetching {symbol} {interval} data ({years} years, ~{total_candles:,} candles)...")

    while current_start < end_time:
        klines = fetch_klines(symbol, interval, current_start, end_time)

        if not klines:
            break

        all_data.extend(klines)
        batch_count += 1

        # Update progress
        progress = min(100, (batch_count / batches_needed) * 100)
        if progress_callback:
            progress_callback(progress, f"Fetched {len(all_data):,} candles")
        else:
            print(f"  Progress: {progress:.1f}% ({len(all_data):,} candles)", end='\r')

        # Move to next batch
        last_open_time = klines[-1][0]
        current_start = last_open_time + 1

        # Rate limiting
        time.sleep(0.1)

    print(f"\n  Completed: {len(all_data):,} total candles fetched")

    return klines_to_dataframe(all_data)

def get_csv_path(coin: str, interval: str) -> str:
    """Get the CSV file path for a coin and interval"""
    return os.path.join(DATA_DIR, f"binance_{coin}_{interval}_candles.csv")

def load_existing_data(coin: str, interval: str) -> pd.DataFrame:
    """Load existing CSV data if it exists"""
    csv_path = get_csv_path(coin, interval)
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            return df
        except Exception as e:
            print(f"Error loading {csv_path}: {e}")
    return pd.DataFrame()

def save_data(df: pd.DataFrame, coin: str, interval: str):
    """Save DataFrame to CSV"""
    csv_path = get_csv_path(coin, interval)
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df):,} candles to {csv_path}")

def update_data(coin: str, interval: str, progress_callback=None) -> pd.DataFrame:
    """
    Update existing data with new candles or fetch full history if needed

    Returns:
        Updated DataFrame
    """
    symbol = SYMBOLS.get(coin.lower())
    if not symbol:
        raise ValueError(f"Unknown coin: {coin}")

    existing_df = load_existing_data(coin, interval)

    if existing_df.empty:
        # No existing data, fetch full history
        print(f"No existing data for {coin} {interval}, fetching full 4-year history...")
        new_df = fetch_historical_data(symbol, interval, years=4, progress_callback=progress_callback)
        if not new_df.empty:
            save_data(new_df, coin, interval)
        return new_df

    # Get last timestamp from existing data
    last_datetime = existing_df['datetime_utc'].iloc[-1]
    last_dt = datetime.strptime(last_datetime.replace(' UTC', ''), '%Y-%m-%d %H:%M:%S')

    # Fetch new data from last timestamp
    start_time = int(last_dt.timestamp() * 1000) + 1
    end_time = int(datetime.now().timestamp() * 1000)

    print(f"Updating {coin} {interval} from {last_datetime}...")

    all_new_data = []
    current_start = start_time

    while current_start < end_time:
        klines = fetch_klines(symbol, interval, current_start, end_time)
        if not klines:
            break

        all_new_data.extend(klines)
        last_open_time = klines[-1][0]
        current_start = last_open_time + 1
        time.sleep(0.1)

    if all_new_data:
        new_df = klines_to_dataframe(all_new_data)

        # Combine and deduplicate
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=['datetime_utc'], keep='last')
        combined_df = combined_df.sort_values('datetime_utc').reset_index(drop=True)

        save_data(combined_df, coin, interval)
        print(f"  Added {len(new_df)} new candles")
        return combined_df
    else:
        print("  No new candles to add")
        return existing_df

def fetch_all_data(years: int = 4, progress_callback=None):
    """
    Fetch or update all data for all coins and intervals
    """
    total_tasks = len(SYMBOLS) * len(INTERVALS)
    completed = 0

    for coin in SYMBOLS.keys():
        for interval in INTERVALS.keys():
            print(f"\n{'='*50}")
            print(f"Processing {coin.upper()} {interval}...")
            print(f"{'='*50}")

            try:
                update_data(coin, interval, progress_callback)
            except Exception as e:
                print(f"Error processing {coin} {interval}: {e}")

            completed += 1
            overall_progress = (completed / total_tasks) * 100
            print(f"\nOverall progress: {overall_progress:.1f}% ({completed}/{total_tasks})")

            # Rate limiting between different data fetches
            time.sleep(0.5)

def get_live_price(symbol: str) -> dict:
    """Fetch current live price from Binance"""
    try:
        ticker_url = "https://api.binance.com/api/v3/ticker/24hr"
        response = requests.get(ticker_url, params={'symbol': symbol}, timeout=10)
        response.raise_for_status()
        data = response.json()
        return {
            'symbol': symbol,
            'price': float(data['lastPrice']),
            'change_24h': float(data['priceChangePercent']),
            'high_24h': float(data['highPrice']),
            'low_24h': float(data['lowPrice']),
            'volume_24h': float(data['volume']),
            'timestamp': datetime.now().isoformat()
        }
    except Exception as e:
        print(f"Error fetching live price for {symbol}: {e}")
        return None

def get_all_live_prices() -> dict:
    """Get live prices for all tracked symbols"""
    prices = {}
    for coin, symbol in SYMBOLS.items():
        prices[coin] = get_live_price(symbol)
    return prices


if __name__ == "__main__":
    print("Starting Binance data fetch...")
    print("This will fetch 4 years of historical data for BTC, ETH, and XRP")
    print("Intervals: 1m, 5m, 15m, 1h")
    print("-" * 50)

    fetch_all_data(years=4)

    print("\n" + "=" * 50)
    print("Data fetch complete!")
    print("=" * 50)
