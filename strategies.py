"""
Trading Strategies - Common technical analysis strategies with high win rates
Based on well-documented strategies from technical analysis literature
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class Signal(Enum):
    STRONG_BUY = "STRONG BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG SELL"


@dataclass
class TradeSetup:
    """Represents a complete trade setup with entry, exit, and stop loss"""
    signal: Signal
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float
    strategy_name: str
    confidence: float
    reasoning: str
    indicators: Dict


def calculate_sma(df: pd.DataFrame, period: int, column: str = 'close') -> pd.Series:
    """Calculate Simple Moving Average"""
    return df[column].rolling(window=period).mean()


def calculate_ema(df: pd.DataFrame, period: int, column: str = 'close') -> pd.Series:
    """Calculate Exponential Moving Average"""
    return df[column].ewm(span=period, adjust=False).mean()


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index

    RSI is a momentum indicator that measures speed and magnitude of price changes.
    - RSI > 70: Overbought (potential sell signal)
    - RSI < 30: Oversold (potential buy signal)
    """
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate MACD (Moving Average Convergence Divergence)

    Returns: (MACD line, Signal line, Histogram)
    - MACD crossing above Signal: Bullish
    - MACD crossing below Signal: Bearish
    """
    ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['close'].ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


def calculate_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate Bollinger Bands

    Returns: (Upper band, Middle band/SMA, Lower band)
    - Price touching lower band: Potential buy (oversold)
    - Price touching upper band: Potential sell (overbought)
    """
    middle = df['close'].rolling(window=period).mean()
    std = df['close'].rolling(window=period).std()

    upper = middle + (std * std_dev)
    lower = middle - (std * std_dev)

    return upper, middle, lower


def calculate_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
    """
    Calculate Stochastic Oscillator

    Returns: (%K, %D)
    - %K > 80 and %D > 80: Overbought
    - %K < 20 and %D < 20: Oversold
    """
    lowest_low = df['low'].rolling(window=k_period).min()
    highest_high = df['high'].rolling(window=k_period).max()

    k = 100 * (df['close'] - lowest_low) / (highest_high - lowest_low)
    d = k.rolling(window=d_period).mean()

    return k, d


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Average True Range (ATR) for volatility

    Used for setting stop losses and position sizing
    """
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift())
    low_close = abs(df['low'] - df['close'].shift())

    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.rolling(window=period).mean()

    return atr


def calculate_support_resistance(df: pd.DataFrame, lookback: int = 50) -> Dict:
    """
    Calculate support and resistance levels

    Uses recent highs and lows to identify key levels
    """
    recent = df.tail(lookback)

    # Find swing highs and lows
    highs = recent.nlargest(5, 'high')['high'].tolist()
    lows = recent.nsmallest(5, 'low')['low'].tolist()

    current_price = df['close'].iloc[-1]

    # Nearest resistance (above current price)
    resistances = [h for h in highs if h > current_price]
    nearest_resistance = min(resistances) if resistances else None

    # Nearest support (below current price)
    supports = [l for l in lows if l < current_price]
    nearest_support = max(supports) if supports else None

    return {
        'current_price': current_price,
        'nearest_support': nearest_support,
        'nearest_resistance': nearest_resistance,
        'all_supports': sorted(supports, reverse=True) if supports else [],
        'all_resistances': sorted(resistances) if resistances else []
    }


def calculate_volume_profile(df: pd.DataFrame, lookback: int = 20) -> Dict:
    """
    Analyze volume patterns

    - Increasing volume with price rise: Strong bullish
    - Increasing volume with price fall: Strong bearish
    - Decreasing volume: Weakening trend
    """
    recent = df.tail(lookback)

    avg_volume = recent['volume'].mean()
    current_volume = df['volume'].iloc[-1]
    volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1

    # Volume trend
    vol_change = df['volume'].pct_change().tail(5).mean()

    # Price-volume correlation
    price_change = df['close'].pct_change().tail(lookback)
    vol_recent = df['volume'].tail(lookback)
    correlation = price_change.corr(vol_recent)

    return {
        'current_volume': current_volume,
        'average_volume': avg_volume,
        'volume_ratio': volume_ratio,
        'volume_trend': 'INCREASING' if vol_change > 0.1 else ('DECREASING' if vol_change < -0.1 else 'STABLE'),
        'price_volume_correlation': correlation
    }


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add all technical indicators to the dataframe"""
    df = df.copy()

    # Moving Averages
    df['sma_20'] = calculate_sma(df, 20)
    df['sma_50'] = calculate_sma(df, 50)
    df['sma_200'] = calculate_sma(df, 200)
    df['ema_12'] = calculate_ema(df, 12)
    df['ema_26'] = calculate_ema(df, 26)

    # RSI
    df['rsi'] = calculate_rsi(df)

    # MACD
    df['macd'], df['macd_signal'], df['macd_histogram'] = calculate_macd(df)

    # Bollinger Bands
    df['bb_upper'], df['bb_middle'], df['bb_lower'] = calculate_bollinger_bands(df)

    # Stochastic
    df['stoch_k'], df['stoch_d'] = calculate_stochastic(df)

    # ATR
    df['atr'] = calculate_atr(df)

    return df


def get_rsi_signal(df: pd.DataFrame) -> Dict:
    """
    RSI Strategy Signal

    - RSI < 30: Oversold - Buy signal
    - RSI > 70: Overbought - Sell signal
    - RSI 30-70: Neutral

    Win rate: ~55-60% when combined with trend
    """
    rsi = df['rsi'].iloc[-1] if 'rsi' in df.columns else calculate_rsi(df).iloc[-1]
    rsi_prev = df['rsi'].iloc[-2] if 'rsi' in df.columns else calculate_rsi(df).iloc[-2]

    if pd.isna(rsi):
        return {'signal': Signal.HOLD, 'value': None, 'reasoning': 'Insufficient data'}

    if rsi < 30:
        if rsi > rsi_prev:  # RSI turning up from oversold
            return {
                'signal': Signal.STRONG_BUY,
                'value': rsi,
                'reasoning': f'RSI ({rsi:.1f}) oversold and turning up - strong buy signal'
            }
        return {
            'signal': Signal.BUY,
            'value': rsi,
            'reasoning': f'RSI ({rsi:.1f}) in oversold territory - buy signal'
        }
    elif rsi > 70:
        if rsi < rsi_prev:  # RSI turning down from overbought
            return {
                'signal': Signal.STRONG_SELL,
                'value': rsi,
                'reasoning': f'RSI ({rsi:.1f}) overbought and turning down - strong sell signal'
            }
        return {
            'signal': Signal.SELL,
            'value': rsi,
            'reasoning': f'RSI ({rsi:.1f}) in overbought territory - sell signal'
        }
    else:
        return {
            'signal': Signal.HOLD,
            'value': rsi,
            'reasoning': f'RSI ({rsi:.1f}) in neutral zone - no clear signal'
        }


def get_macd_signal(df: pd.DataFrame) -> Dict:
    """
    MACD Strategy Signal

    - MACD crosses above Signal line: Bullish crossover - Buy
    - MACD crosses below Signal line: Bearish crossover - Sell
    - Histogram increasing: Momentum strengthening

    Win rate: ~55-65% in trending markets
    """
    if 'macd' not in df.columns:
        macd, signal, histogram = calculate_macd(df)
    else:
        macd = df['macd']
        signal = df['macd_signal']
        histogram = df['macd_histogram']

    current_macd = macd.iloc[-1]
    current_signal = signal.iloc[-1]
    current_hist = histogram.iloc[-1]
    prev_hist = histogram.iloc[-2]

    if pd.isna(current_macd):
        return {'signal': Signal.HOLD, 'value': None, 'reasoning': 'Insufficient data'}

    # Check for crossover
    prev_macd = macd.iloc[-2]
    prev_signal_val = signal.iloc[-2]

    # Bullish crossover
    if prev_macd <= prev_signal_val and current_macd > current_signal:
        return {
            'signal': Signal.BUY,
            'macd': current_macd,
            'signal_line': current_signal,
            'histogram': current_hist,
            'reasoning': 'MACD bullish crossover - buy signal'
        }
    # Bearish crossover
    elif prev_macd >= prev_signal_val and current_macd < current_signal:
        return {
            'signal': Signal.SELL,
            'macd': current_macd,
            'signal_line': current_signal,
            'histogram': current_hist,
            'reasoning': 'MACD bearish crossover - sell signal'
        }
    # Momentum analysis
    elif current_macd > current_signal:
        if current_hist > prev_hist:
            return {
                'signal': Signal.BUY,
                'macd': current_macd,
                'signal_line': current_signal,
                'histogram': current_hist,
                'reasoning': 'MACD above signal with increasing momentum - bullish'
            }
        return {
            'signal': Signal.HOLD,
            'macd': current_macd,
            'signal_line': current_signal,
            'histogram': current_hist,
            'reasoning': 'MACD above signal but momentum weakening'
        }
    else:
        return {
            'signal': Signal.HOLD,
            'macd': current_macd,
            'signal_line': current_signal,
            'histogram': current_hist,
            'reasoning': 'MACD below signal line - bearish bias'
        }


def get_bollinger_signal(df: pd.DataFrame) -> Dict:
    """
    Bollinger Bands Strategy Signal

    - Price below lower band: Oversold - Potential buy
    - Price above upper band: Overbought - Potential sell
    - Squeeze (bands narrowing): Breakout incoming

    Win rate: ~55-60% for mean reversion
    """
    if 'bb_upper' not in df.columns:
        upper, middle, lower = calculate_bollinger_bands(df)
    else:
        upper = df['bb_upper']
        middle = df['bb_middle']
        lower = df['bb_lower']

    current_price = df['close'].iloc[-1]
    current_upper = upper.iloc[-1]
    current_lower = lower.iloc[-1]
    current_middle = middle.iloc[-1]

    if pd.isna(current_upper):
        return {'signal': Signal.HOLD, 'value': None, 'reasoning': 'Insufficient data'}

    # Calculate band width for squeeze detection
    band_width = (current_upper - current_lower) / current_middle
    avg_band_width = ((upper - lower) / middle).tail(20).mean()

    # Position within bands (0 = lower, 1 = upper)
    position = (current_price - current_lower) / (current_upper - current_lower) if (current_upper - current_lower) > 0 else 0.5

    if current_price < current_lower:
        return {
            'signal': Signal.BUY,
            'position': position,
            'band_width': band_width,
            'reasoning': f'Price below lower Bollinger Band - oversold, potential bounce'
        }
    elif current_price > current_upper:
        return {
            'signal': Signal.SELL,
            'position': position,
            'band_width': band_width,
            'reasoning': f'Price above upper Bollinger Band - overbought, potential pullback'
        }
    elif band_width < avg_band_width * 0.5:
        return {
            'signal': Signal.HOLD,
            'position': position,
            'band_width': band_width,
            'reasoning': 'Bollinger Band squeeze detected - volatility breakout expected'
        }
    else:
        return {
            'signal': Signal.HOLD,
            'position': position,
            'band_width': band_width,
            'reasoning': f'Price within Bollinger Bands ({position*100:.0f}% position)'
        }


def get_ma_crossover_signal(df: pd.DataFrame) -> Dict:
    """
    Moving Average Crossover Strategy

    - Fast MA crosses above Slow MA: Golden cross - Buy
    - Fast MA crosses below Slow MA: Death cross - Sell
    - Price above both MAs: Bullish trend
    - Price below both MAs: Bearish trend

    Win rate: ~55-60% in trending markets
    """
    if 'sma_20' not in df.columns:
        sma_20 = calculate_sma(df, 20)
        sma_50 = calculate_sma(df, 50)
    else:
        sma_20 = df['sma_20']
        sma_50 = df['sma_50']

    current_price = df['close'].iloc[-1]
    current_sma20 = sma_20.iloc[-1]
    current_sma50 = sma_50.iloc[-1]
    prev_sma20 = sma_20.iloc[-2]
    prev_sma50 = sma_50.iloc[-2]

    if pd.isna(current_sma50):
        return {'signal': Signal.HOLD, 'value': None, 'reasoning': 'Insufficient data for 50 SMA'}

    # Check for crossover
    if prev_sma20 <= prev_sma50 and current_sma20 > current_sma50:
        return {
            'signal': Signal.STRONG_BUY,
            'sma_20': current_sma20,
            'sma_50': current_sma50,
            'reasoning': 'Golden Cross - SMA 20 crossed above SMA 50 - Strong buy signal'
        }
    elif prev_sma20 >= prev_sma50 and current_sma20 < current_sma50:
        return {
            'signal': Signal.STRONG_SELL,
            'sma_20': current_sma20,
            'sma_50': current_sma50,
            'reasoning': 'Death Cross - SMA 20 crossed below SMA 50 - Strong sell signal'
        }
    elif current_price > current_sma20 > current_sma50:
        return {
            'signal': Signal.BUY,
            'sma_20': current_sma20,
            'sma_50': current_sma50,
            'reasoning': 'Price above rising moving averages - Bullish trend'
        }
    elif current_price < current_sma20 < current_sma50:
        return {
            'signal': Signal.SELL,
            'sma_20': current_sma20,
            'sma_50': current_sma50,
            'reasoning': 'Price below falling moving averages - Bearish trend'
        }
    else:
        return {
            'signal': Signal.HOLD,
            'sma_20': current_sma20,
            'sma_50': current_sma50,
            'reasoning': 'Mixed signals from moving averages'
        }


def get_combined_signal(df: pd.DataFrame) -> Dict:
    """
    Combine all strategy signals into a unified recommendation

    Weights:
    - RSI: 25%
    - MACD: 25%
    - Bollinger: 20%
    - MA Crossover: 30%

    Returns overall recommendation with confidence
    """
    df = add_all_indicators(df)

    rsi_signal = get_rsi_signal(df)
    macd_signal = get_macd_signal(df)
    bb_signal = get_bollinger_signal(df)
    ma_signal = get_ma_crossover_signal(df)

    # Convert signals to numeric scores
    signal_scores = {
        Signal.STRONG_BUY: 2,
        Signal.BUY: 1,
        Signal.HOLD: 0,
        Signal.SELL: -1,
        Signal.STRONG_SELL: -2
    }

    weights = {
        'rsi': 0.25,
        'macd': 0.25,
        'bollinger': 0.20,
        'ma_crossover': 0.30
    }

    signals = {
        'rsi': rsi_signal,
        'macd': macd_signal,
        'bollinger': bb_signal,
        'ma_crossover': ma_signal
    }

    # Calculate weighted score
    total_score = 0
    for name, signal in signals.items():
        score = signal_scores.get(signal['signal'], 0)
        total_score += score * weights[name]

    # Determine overall signal
    if total_score >= 1.5:
        overall_signal = Signal.STRONG_BUY
    elif total_score >= 0.5:
        overall_signal = Signal.BUY
    elif total_score <= -1.5:
        overall_signal = Signal.STRONG_SELL
    elif total_score <= -0.5:
        overall_signal = Signal.SELL
    else:
        overall_signal = Signal.HOLD

    # Calculate confidence based on agreement
    agreeing_signals = sum(1 for s in signals.values() if s['signal'] == overall_signal)
    confidence = (agreeing_signals / len(signals)) * 100

    # Count buy vs sell signals
    buy_signals = sum(1 for s in signals.values() if s['signal'] in [Signal.BUY, Signal.STRONG_BUY])
    sell_signals = sum(1 for s in signals.values() if s['signal'] in [Signal.SELL, Signal.STRONG_SELL])

    return {
        'overall_signal': overall_signal,
        'score': round(total_score, 2),
        'confidence': round(confidence, 1),
        'buy_signals': buy_signals,
        'sell_signals': sell_signals,
        'neutral_signals': len(signals) - buy_signals - sell_signals,
        'individual_signals': signals,
        'reasoning': f"{buy_signals} buy, {sell_signals} sell, {len(signals) - buy_signals - sell_signals} neutral indicators"
    }


def generate_trade_setup(df: pd.DataFrame, signal: Signal) -> TradeSetup:
    """
    Generate a complete trade setup with entry, stop loss, and take profit

    Uses ATR-based stop loss and 2:1 risk-reward ratio
    """
    current_price = df['close'].iloc[-1]

    if 'atr' not in df.columns:
        atr = calculate_atr(df).iloc[-1]
    else:
        atr = df['atr'].iloc[-1]

    if pd.isna(atr):
        atr = current_price * 0.02  # Default 2% if ATR not available

    # Support/Resistance for more intelligent levels
    sr_levels = calculate_support_resistance(df)

    if signal in [Signal.BUY, Signal.STRONG_BUY]:
        entry = current_price
        stop_loss = max(entry - (2 * atr), sr_levels['nearest_support']) if sr_levels['nearest_support'] else entry - (2 * atr)
        risk = entry - stop_loss
        take_profit = entry + (2 * risk)  # 2:1 reward-risk

        if sr_levels['nearest_resistance'] and sr_levels['nearest_resistance'] < take_profit:
            take_profit = sr_levels['nearest_resistance']

    elif signal in [Signal.SELL, Signal.STRONG_SELL]:
        entry = current_price
        stop_loss = min(entry + (2 * atr), sr_levels['nearest_resistance']) if sr_levels['nearest_resistance'] else entry + (2 * atr)
        risk = stop_loss - entry
        take_profit = entry - (2 * risk)  # 2:1 reward-risk

        if sr_levels['nearest_support'] and sr_levels['nearest_support'] > take_profit:
            take_profit = sr_levels['nearest_support']
    else:
        # HOLD - no trade setup
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=0,
            take_profit=0,
            risk_reward_ratio=0,
            strategy_name="NO TRADE",
            confidence=0,
            reasoning="No clear signal - do not enter trade",
            indicators={}
        )

    risk_reward = abs(take_profit - entry) / abs(entry - stop_loss) if abs(entry - stop_loss) > 0 else 0

    return TradeSetup(
        signal=signal,
        entry_price=round(entry, 2),
        stop_loss=round(stop_loss, 2),
        take_profit=round(take_profit, 2),
        risk_reward_ratio=round(risk_reward, 2),
        strategy_name="Combined Technical Analysis",
        confidence=65,  # Base confidence for combined strategy
        reasoning=f"{'Buy' if signal in [Signal.BUY, Signal.STRONG_BUY] else 'Sell'} setup with {risk_reward:.1f}:1 R:R",
        indicators={
            'atr': round(atr, 2),
            'support': sr_levels['nearest_support'],
            'resistance': sr_levels['nearest_resistance']
        }
    )


def get_strategy_summary(df: pd.DataFrame) -> Dict:
    """Get complete strategy analysis for display"""
    combined = get_combined_signal(df)
    setup = generate_trade_setup(df, combined['overall_signal'])
    volume = calculate_volume_profile(df)
    sr_levels = calculate_support_resistance(df)

    return {
        'signal': combined['overall_signal'].value,
        'score': combined['score'],
        'confidence': combined['confidence'],
        'buy_signals': combined['buy_signals'],
        'sell_signals': combined['sell_signals'],
        'neutral_signals': combined['neutral_signals'],
        'reasoning': combined['reasoning'],
        'individual_signals': {
            k: {'signal': v['signal'].value, 'reasoning': v['reasoning']}
            for k, v in combined['individual_signals'].items()
        },
        'trade_setup': {
            'action': setup.signal.value,
            'entry': setup.entry_price,
            'stop_loss': setup.stop_loss,
            'take_profit': setup.take_profit,
            'risk_reward': setup.risk_reward_ratio
        },
        'volume_analysis': volume,
        'support_resistance': sr_levels
    }


if __name__ == "__main__":
    # Test with sample data
    import os
    DATA_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(DATA_DIR, "binance_btc_1h_candles.csv")

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        summary = get_strategy_summary(df)

        print("Strategy Analysis Summary")
        print("=" * 50)
        print(f"Signal: {summary['signal']}")
        print(f"Confidence: {summary['confidence']}%")
        print(f"Score: {summary['score']}")
        print(f"\nIndividual Signals:")
        for name, sig in summary['individual_signals'].items():
            print(f"  {name}: {sig['signal']} - {sig['reasoning']}")
        print(f"\nTrade Setup:")
        print(f"  Entry: ${summary['trade_setup']['entry']:,.2f}")
        print(f"  Stop Loss: ${summary['trade_setup']['stop_loss']:,.2f}")
        print(f"  Take Profit: ${summary['trade_setup']['take_profit']:,.2f}")
        print(f"  Risk/Reward: {summary['trade_setup']['risk_reward']}")
    else:
        print("No data file found. Run data_fetcher.py first.")
