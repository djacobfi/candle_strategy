"""
Pattern Analyzer - Analyzes candle patterns by day/time for repetitive behavior
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def load_candle_data(coin: str, interval: str) -> pd.DataFrame:
    """Load candle data from CSV"""
    csv_path = os.path.join(DATA_DIR, f"binance_{coin}_{interval}_candles.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df['datetime'] = pd.to_datetime(df['date_ny'] + ' ' + df['time_ny'])
        df['day_of_week'] = df['datetime'].dt.day_name()
        df['hour'] = df['datetime'].dt.hour
        df['minute'] = df['datetime'].dt.minute
        df['week_of_year'] = df['datetime'].dt.isocalendar().week
        df['month'] = df['datetime'].dt.month
        df['year'] = df['datetime'].dt.year
        return df
    return pd.DataFrame()


def analyze_time_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze patterns by day of week and time

    Returns DataFrame with columns:
    - day_of_week
    - time
    - bullish_count
    - bearish_count
    - total_count
    - bullish_rate (win rate for bullish)
    - bearish_rate (win rate for bearish)
    - dominant_direction (BULLISH or BEARISH)
    - confidence (how confident based on sample size)
    """
    patterns = []

    # Group by day of week and time
    grouped = df.groupby(['day_of_week', 'time_ny'])

    for (day, time), group in grouped:
        bullish_count = (group['candle_status'] == 'BULLISH').sum()
        bearish_count = (group['candle_status'] == 'BEARISH').sum()
        neutral_count = (group['candle_status'] == 'NEUTRAL').sum()
        total = len(group)

        bullish_rate = (bullish_count / total * 100) if total > 0 else 0
        bearish_rate = (bearish_count / total * 100) if total > 0 else 0

        # Determine dominant direction
        if bullish_rate > bearish_rate:
            dominant = 'BULLISH'
            win_rate = bullish_rate
        else:
            dominant = 'BEARISH'
            win_rate = bearish_rate

        # Calculate confidence based on sample size and win rate difference
        sample_confidence = min(100, (total / 50) * 100)  # More samples = more confidence
        rate_confidence = abs(bullish_rate - bearish_rate)  # Bigger difference = more confidence
        confidence = (sample_confidence * 0.5 + rate_confidence * 0.5)

        # Get historical results for chart
        group_sorted = group.sort_values('datetime')
        history = group_sorted[['datetime', 'candle_status', 'price_change_pct']].to_dict('records')

        patterns.append({
            'day_of_week': day,
            'time': time,
            'bullish_count': int(bullish_count),
            'bearish_count': int(bearish_count),
            'neutral_count': int(neutral_count),
            'total_count': int(total),
            'bullish_rate': round(bullish_rate, 2),
            'bearish_rate': round(bearish_rate, 2),
            'dominant_direction': dominant,
            'win_rate': round(win_rate, 2),
            'confidence': round(confidence, 2),
            'avg_price_change': round(group['price_change_pct'].mean(), 4),
            'avg_bullish_change': round(group[group['candle_status'] == 'BULLISH']['price_change_pct'].mean(), 4) if bullish_count > 0 else 0,
            'avg_bearish_change': round(group[group['candle_status'] == 'BEARISH']['price_change_pct'].mean(), 4) if bearish_count > 0 else 0
        })

    patterns_df = pd.DataFrame(patterns)

    # Sort by day of week order
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    patterns_df['day_order'] = patterns_df['day_of_week'].map({d: i for i, d in enumerate(day_order)})
    patterns_df = patterns_df.sort_values(['day_order', 'time']).drop('day_order', axis=1)

    return patterns_df


def analyze_alternating_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze alternating patterns (e.g., bullish then bearish next week)

    Checks if a bullish candle at a specific time tends to be followed by
    a bearish candle at the same time next week (and vice versa)
    """
    patterns = []

    # Group by day of week and time
    grouped = df.groupby(['day_of_week', 'time_ny'])

    for (day, time), group in grouped:
        group_sorted = group.sort_values('datetime').reset_index(drop=True)

        if len(group_sorted) < 2:
            continue

        # Analyze consecutive weeks
        same_direction = 0
        alternate_direction = 0
        bull_to_bear = 0
        bear_to_bull = 0
        bull_to_bull = 0
        bear_to_bear = 0

        for i in range(1, len(group_sorted)):
            prev_status = group_sorted.iloc[i-1]['candle_status']
            curr_status = group_sorted.iloc[i]['candle_status']

            if prev_status in ['BULLISH', 'BEARISH'] and curr_status in ['BULLISH', 'BEARISH']:
                if prev_status == curr_status:
                    same_direction += 1
                    if prev_status == 'BULLISH':
                        bull_to_bull += 1
                    else:
                        bear_to_bear += 1
                else:
                    alternate_direction += 1
                    if prev_status == 'BULLISH':
                        bull_to_bear += 1
                    else:
                        bear_to_bull += 1

        total_transitions = same_direction + alternate_direction
        if total_transitions == 0:
            continue

        same_rate = (same_direction / total_transitions * 100)
        alternate_rate = (alternate_direction / total_transitions * 100)

        # Determine dominant pattern
        if same_rate > alternate_rate:
            dominant_pattern = 'CONTINUATION'
            pattern_rate = same_rate
        else:
            dominant_pattern = 'REVERSAL'
            pattern_rate = alternate_rate

        patterns.append({
            'day_of_week': day,
            'time': time,
            'total_transitions': total_transitions,
            'same_direction_count': same_direction,
            'alternate_direction_count': alternate_direction,
            'bull_to_bull': bull_to_bull,
            'bear_to_bear': bear_to_bear,
            'bull_to_bear': bull_to_bear,
            'bear_to_bull': bear_to_bull,
            'continuation_rate': round(same_rate, 2),
            'reversal_rate': round(alternate_rate, 2),
            'dominant_pattern': dominant_pattern,
            'pattern_rate': round(pattern_rate, 2)
        })

    return pd.DataFrame(patterns)


def get_pattern_history(df: pd.DataFrame, day: str, time: str) -> pd.DataFrame:
    """Get historical candles for a specific day/time pattern"""
    filtered = df[(df['day_of_week'] == day) & (df['time_ny'] == time)].copy()
    filtered = filtered.sort_values('datetime')
    return filtered


def find_high_confidence_patterns(patterns_df: pd.DataFrame, min_win_rate: float = 55, min_samples: int = 50) -> pd.DataFrame:
    """Find patterns with high win rates and sufficient samples"""
    filtered = patterns_df[
        (patterns_df['win_rate'] >= min_win_rate) &
        (patterns_df['total_count'] >= min_samples)
    ].copy()
    filtered = filtered.sort_values('win_rate', ascending=False)
    return filtered


def get_current_recommendation(patterns_df: pd.DataFrame, threshold: float = 55) -> Dict:
    """
    Get trading recommendation for current time

    Returns dict with:
    - current_time
    - day_of_week
    - recommendation (BUY, SELL, HOLD)
    - confidence
    - win_rate
    - reasoning
    """
    now = datetime.now()
    day = now.strftime('%A')
    time = now.strftime('%H:00')  # Round to hour for 1h candles

    # Find matching pattern
    match = patterns_df[(patterns_df['day_of_week'] == day) & (patterns_df['time'] == time)]

    if match.empty:
        return {
            'current_time': now.strftime('%Y-%m-%d %H:%M'),
            'day_of_week': day,
            'time': time,
            'recommendation': 'NO DATA',
            'confidence': 0,
            'win_rate': 0,
            'reasoning': 'No historical data available for this time slot'
        }

    pattern = match.iloc[0]

    if pattern['win_rate'] < threshold:
        recommendation = 'HOLD'
        reasoning = f"Win rate ({pattern['win_rate']}%) below threshold ({threshold}%)"
    elif pattern['dominant_direction'] == 'BULLISH':
        recommendation = 'BUY'
        reasoning = f"Historically {pattern['bullish_count']}/{pattern['total_count']} candles were bullish at this time"
    else:
        recommendation = 'SELL'
        reasoning = f"Historically {pattern['bearish_count']}/{pattern['total_count']} candles were bearish at this time"

    return {
        'current_time': now.strftime('%Y-%m-%d %H:%M'),
        'day_of_week': day,
        'time': time,
        'recommendation': recommendation,
        'dominant_direction': pattern['dominant_direction'],
        'confidence': pattern['confidence'],
        'win_rate': pattern['win_rate'],
        'bullish_count': pattern['bullish_count'],
        'bearish_count': pattern['bearish_count'],
        'total_count': pattern['total_count'],
        'avg_price_change': pattern['avg_price_change'],
        'reasoning': reasoning
    }


def get_upcoming_opportunities(patterns_df: pd.DataFrame, hours_ahead: int = 24, min_win_rate: float = 55) -> List[Dict]:
    """
    Get upcoming high-probability trading opportunities

    Returns list of opportunities in the next N hours
    """
    opportunities = []
    now = datetime.now()

    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

    for i in range(hours_ahead):
        future_time = now + timedelta(hours=i)
        day = future_time.strftime('%A')
        time = future_time.strftime('%H:00')

        match = patterns_df[(patterns_df['day_of_week'] == day) & (patterns_df['time'] == time)]

        if not match.empty:
            pattern = match.iloc[0]
            if pattern['win_rate'] >= min_win_rate:
                opportunities.append({
                    'datetime': future_time.strftime('%Y-%m-%d %H:%M'),
                    'day_of_week': day,
                    'time': time,
                    'direction': pattern['dominant_direction'],
                    'win_rate': pattern['win_rate'],
                    'confidence': pattern['confidence'],
                    'total_samples': pattern['total_count'],
                    'hours_from_now': i
                })

    return opportunities


def analyze_failure_distribution(df: pd.DataFrame, day: str, time: str, dominant_direction: str) -> Dict:
    """
    Analyze when failures occur for a specific pattern

    Returns distribution of failures by month/year
    """
    filtered = df[(df['day_of_week'] == day) & (df['time_ny'] == time)].copy()

    # Define failure based on dominant direction
    if dominant_direction == 'BULLISH':
        failures = filtered[filtered['candle_status'] == 'BEARISH']
    else:
        failures = filtered[filtered['candle_status'] == 'BULLISH']

    # Analyze by month
    monthly_failures = failures.groupby(['year', 'month']).size().reset_index(name='failure_count')

    # Analyze by season
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'

    failures['season'] = failures['month'].apply(get_season)
    seasonal_failures = failures.groupby('season').size().to_dict()

    return {
        'total_failures': len(failures),
        'total_samples': len(filtered),
        'failure_rate': round(len(failures) / len(filtered) * 100, 2) if len(filtered) > 0 else 0,
        'monthly_distribution': monthly_failures.to_dict('records'),
        'seasonal_distribution': seasonal_failures,
        'failure_dates': failures['datetime'].tolist()
    }


def get_pattern_summary(coin: str, interval: str) -> Dict:
    """Get comprehensive pattern summary for a coin and interval"""
    df = load_candle_data(coin, interval)

    if df.empty:
        return {'error': f'No data available for {coin} {interval}'}

    patterns_df = analyze_time_patterns(df)
    alternating_df = analyze_alternating_patterns(df)
    high_confidence = find_high_confidence_patterns(patterns_df)
    current_rec = get_current_recommendation(patterns_df)
    upcoming = get_upcoming_opportunities(patterns_df)

    # Overall statistics
    total_candles = len(df)
    bullish_total = (df['candle_status'] == 'BULLISH').sum()
    bearish_total = (df['candle_status'] == 'BEARISH').sum()

    date_range = {
        'start': df['date_ny'].min(),
        'end': df['date_ny'].max()
    }

    return {
        'coin': coin.upper(),
        'interval': interval,
        'total_candles': total_candles,
        'bullish_total': int(bullish_total),
        'bearish_total': int(bearish_total),
        'bullish_percentage': round(bullish_total / total_candles * 100, 2),
        'date_range': date_range,
        'patterns': patterns_df.to_dict('records'),
        'alternating_patterns': alternating_df.to_dict('records'),
        'high_confidence_patterns': high_confidence.to_dict('records'),
        'current_recommendation': current_rec,
        'upcoming_opportunities': upcoming
    }


if __name__ == "__main__":
    # Test with BTC 1h data
    print("Testing Pattern Analyzer...")
    summary = get_pattern_summary('btc', '1h')

    if 'error' not in summary:
        print(f"\nCoin: {summary['coin']}")
        print(f"Interval: {summary['interval']}")
        print(f"Total Candles: {summary['total_candles']:,}")
        print(f"Date Range: {summary['date_range']['start']} to {summary['date_range']['end']}")
        print(f"Bullish: {summary['bullish_percentage']}%")

        print(f"\nHigh Confidence Patterns ({len(summary['high_confidence_patterns'])}):")
        for p in summary['high_confidence_patterns'][:5]:
            print(f"  {p['day_of_week']} {p['time']}: {p['dominant_direction']} ({p['win_rate']}%)")

        print(f"\nCurrent Recommendation:")
        rec = summary['current_recommendation']
        print(f"  {rec['recommendation']} - {rec['reasoning']}")

        print(f"\nUpcoming Opportunities ({len(summary['upcoming_opportunities'])}):")
        for opp in summary['upcoming_opportunities'][:5]:
            print(f"  {opp['datetime']}: {opp['direction']} ({opp['win_rate']}%)")
    else:
        print(summary['error'])
