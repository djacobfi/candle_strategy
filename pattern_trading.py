"""
Pattern Trading Dashboard - Advanced Chart Pattern Recognition
Analyzes candlestick patterns, chart formations, and behavioral patterns
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_fetcher import get_all_live_prices, update_data, SYMBOLS
from pattern_analyzer import load_candle_data, analyze_time_patterns
from strategies import add_all_indicators

# Page config
st.set_page_config(
    page_title="Pattern Trading",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    .main .block-container {padding-top: 1rem; max-width: 100%;}
    .pattern-bullish {background: linear-gradient(135deg, #1a472a 0%, #2d5a3d 100%); padding: 15px; border-radius: 10px; margin: 5px 0;}
    .pattern-bearish {background: linear-gradient(135deg, #4a1a1a 0%, #5a2d2d 100%); padding: 15px; border-radius: 10px; margin: 5px 0;}
    .pattern-neutral {background: linear-gradient(135deg, #2d2d2d 0%, #3d3d3d 100%); padding: 15px; border-radius: 10px; margin: 5px 0;}
    .big-signal {font-size: 2.5rem; font-weight: bold; text-align: center;}
    .stMetric > div {background-color: #1a1a2e; border-radius: 10px; padding: 10px;}
</style>
""", unsafe_allow_html=True)


# ============== CANDLESTICK PATTERN DETECTION ==============

def detect_doji(df: pd.DataFrame) -> pd.Series:
    """Detect Doji patterns - indecision, potential reversal"""
    body = abs(df['close'] - df['open'])
    total_range = df['high'] - df['low']
    return (body <= total_range * 0.1) & (total_range > 0)


def detect_hammer(df: pd.DataFrame) -> pd.Series:
    """Detect Hammer/Hanging Man - bullish reversal at bottom"""
    body = abs(df['close'] - df['open'])
    lower_shadow = df[['open', 'close']].min(axis=1) - df['low']
    upper_shadow = df['high'] - df[['open', 'close']].max(axis=1)
    return (lower_shadow >= body * 2) & (upper_shadow <= body * 0.5) & (body > 0)


def detect_inverted_hammer(df: pd.DataFrame) -> pd.Series:
    """Detect Inverted Hammer/Shooting Star - potential reversal"""
    body = abs(df['close'] - df['open'])
    lower_shadow = df[['open', 'close']].min(axis=1) - df['low']
    upper_shadow = df['high'] - df[['open', 'close']].max(axis=1)
    return (upper_shadow >= body * 2) & (lower_shadow <= body * 0.5) & (body > 0)


def detect_engulfing(df: pd.DataFrame) -> pd.DataFrame:
    """Detect Bullish and Bearish Engulfing patterns"""
    results = pd.DataFrame(index=df.index)
    results['bullish_engulfing'] = False
    results['bearish_engulfing'] = False

    for i in range(1, len(df)):
        prev = df.iloc[i-1]
        curr = df.iloc[i]

        # Bullish Engulfing: prev bearish, curr bullish, curr body engulfs prev
        if (prev['close'] < prev['open'] and  # prev bearish
            curr['close'] > curr['open'] and  # curr bullish
            curr['open'] <= prev['close'] and  # curr opens at/below prev close
            curr['close'] >= prev['open']):    # curr closes at/above prev open
            results.iloc[i, results.columns.get_loc('bullish_engulfing')] = True

        # Bearish Engulfing: prev bullish, curr bearish, curr body engulfs prev
        if (prev['close'] > prev['open'] and  # prev bullish
            curr['close'] < curr['open'] and  # curr bearish
            curr['open'] >= prev['close'] and  # curr opens at/above prev close
            curr['close'] <= prev['open']):    # curr closes at/below prev open
            results.iloc[i, results.columns.get_loc('bearish_engulfing')] = True

    return results


def detect_morning_evening_star(df: pd.DataFrame) -> pd.DataFrame:
    """Detect Morning Star (bullish) and Evening Star (bearish) patterns"""
    results = pd.DataFrame(index=df.index)
    results['morning_star'] = False
    results['evening_star'] = False

    for i in range(2, len(df)):
        first = df.iloc[i-2]
        middle = df.iloc[i-1]
        third = df.iloc[i]

        middle_body = abs(middle['close'] - middle['open'])
        first_body = abs(first['close'] - first['open'])

        # Morning Star: bearish -> small body -> bullish
        if (first['close'] < first['open'] and  # first bearish
            middle_body < first_body * 0.3 and  # small middle body
            third['close'] > third['open'] and  # third bullish
            third['close'] > (first['open'] + first['close']) / 2):  # closes above midpoint
            results.iloc[i, results.columns.get_loc('morning_star')] = True

        # Evening Star: bullish -> small body -> bearish
        if (first['close'] > first['open'] and  # first bullish
            middle_body < first_body * 0.3 and  # small middle body
            third['close'] < third['open'] and  # third bearish
            third['close'] < (first['open'] + first['close']) / 2):  # closes below midpoint
            results.iloc[i, results.columns.get_loc('evening_star')] = True

    return results


def detect_three_soldiers_crows(df: pd.DataFrame) -> pd.DataFrame:
    """Detect Three White Soldiers (bullish) and Three Black Crows (bearish)"""
    results = pd.DataFrame(index=df.index)
    results['three_white_soldiers'] = False
    results['three_black_crows'] = False

    for i in range(2, len(df)):
        c1, c2, c3 = df.iloc[i-2], df.iloc[i-1], df.iloc[i]

        # Three White Soldiers: three consecutive bullish candles, each closing higher
        if (c1['close'] > c1['open'] and c2['close'] > c2['open'] and c3['close'] > c3['open'] and
            c2['close'] > c1['close'] and c3['close'] > c2['close'] and
            c2['open'] > c1['open'] and c3['open'] > c2['open']):
            results.iloc[i, results.columns.get_loc('three_white_soldiers')] = True

        # Three Black Crows: three consecutive bearish candles, each closing lower
        if (c1['close'] < c1['open'] and c2['close'] < c2['open'] and c3['close'] < c3['open'] and
            c2['close'] < c1['close'] and c3['close'] < c2['close'] and
            c2['open'] < c1['open'] and c3['open'] < c2['open']):
            results.iloc[i, results.columns.get_loc('three_black_crows')] = True

    return results


# ============== CHART PATTERN DETECTION ==============

def detect_double_top_bottom(df: pd.DataFrame, lookback: int = 20) -> dict:
    """Detect Double Top and Double Bottom patterns"""
    results = {'double_top': [], 'double_bottom': []}

    if len(df) < lookback * 2:
        return results

    highs = df['high'].values
    lows = df['low'].values

    for i in range(lookback, len(df) - lookback):
        # Check for double top
        window_highs = highs[i-lookback:i+lookback]
        local_max_idx = np.argmax(window_highs)

        if local_max_idx == lookback:  # Current is local max
            # Look for another similar high
            for j in range(i-lookback, i-5):
                if abs(highs[j] - highs[i]) / highs[i] < 0.02:  # Within 2%
                    results['double_top'].append(i)
                    break

        # Check for double bottom
        local_min_idx = np.argmin(window_highs)
        if local_min_idx == lookback:  # Current is local min
            for j in range(i-lookback, i-5):
                if abs(lows[j] - lows[i]) / lows[i] < 0.02:  # Within 2%
                    results['double_bottom'].append(i)
                    break

    return results


def detect_trend(df: pd.DataFrame, period: int = 20) -> str:
    """Detect current trend direction"""
    if len(df) < period:
        return "UNKNOWN"

    recent = df.tail(period)
    sma = recent['close'].mean()
    current = df['close'].iloc[-1]

    # Check higher highs and higher lows for uptrend
    highs = recent['high'].values
    lows = recent['low'].values

    higher_highs = sum(1 for i in range(1, len(highs)) if highs[i] > highs[i-1])
    higher_lows = sum(1 for i in range(1, len(lows)) if lows[i] > lows[i-1])

    if higher_highs > period * 0.6 and higher_lows > period * 0.6:
        return "STRONG UPTREND"
    elif higher_highs > period * 0.5:
        return "UPTREND"
    elif higher_highs < period * 0.4 and higher_lows < period * 0.4:
        return "STRONG DOWNTREND"
    elif higher_highs < period * 0.5:
        return "DOWNTREND"
    else:
        return "SIDEWAYS"


def detect_support_resistance_zones(df: pd.DataFrame, lookback: int = 100) -> dict:
    """Detect support and resistance zones"""
    recent = df.tail(lookback)
    current_price = df['close'].iloc[-1]

    # Find price levels that have been tested multiple times
    price_levels = []

    for i in range(len(recent)):
        price_levels.append(recent['high'].iloc[i])
        price_levels.append(recent['low'].iloc[i])

    # Cluster nearby prices
    price_levels = sorted(price_levels)
    zones = []
    cluster = [price_levels[0]]

    for i in range(1, len(price_levels)):
        if abs(price_levels[i] - cluster[-1]) / cluster[-1] < 0.005:  # 0.5% tolerance
            cluster.append(price_levels[i])
        else:
            if len(cluster) >= 3:  # At least 3 touches
                zones.append({
                    'level': np.mean(cluster),
                    'strength': len(cluster),
                    'type': 'resistance' if np.mean(cluster) > current_price else 'support'
                })
            cluster = [price_levels[i]]

    # Sort by strength
    zones = sorted(zones, key=lambda x: x['strength'], reverse=True)

    return {
        'support': [z for z in zones if z['type'] == 'support'][:3],
        'resistance': [z for z in zones if z['type'] == 'resistance'][:3]
    }


# ============== MOMENTUM PATTERNS ==============

def detect_momentum_divergence(df: pd.DataFrame) -> dict:
    """Detect bullish and bearish divergences between price and RSI"""
    if 'rsi' not in df.columns:
        return {'bullish_divergence': False, 'bearish_divergence': False}

    recent = df.tail(20)

    # Find local price lows/highs
    price_min_idx = recent['low'].idxmin()
    price_max_idx = recent['high'].idxmax()

    # Bullish divergence: price makes lower low, RSI makes higher low
    bullish_div = False
    bearish_div = False

    for i in range(5, len(recent)-1):
        # Check for bullish divergence
        if (recent['low'].iloc[i] < recent['low'].iloc[i-5:i].min() and
            recent['rsi'].iloc[i] > recent['rsi'].iloc[i-5:i].min()):
            bullish_div = True

        # Check for bearish divergence
        if (recent['high'].iloc[i] > recent['high'].iloc[i-5:i].max() and
            recent['rsi'].iloc[i] < recent['rsi'].iloc[i-5:i].max()):
            bearish_div = True

    return {'bullish_divergence': bullish_div, 'bearish_divergence': bearish_div}


# ============== VOLUME PATTERNS ==============

def detect_volume_patterns(df: pd.DataFrame) -> dict:
    """Detect volume-based patterns"""
    if len(df) < 20:
        return {}

    avg_volume = df['volume'].tail(20).mean()
    current_volume = df['volume'].iloc[-1]
    prev_volume = df['volume'].iloc[-2]

    # Volume spike
    volume_spike = current_volume > avg_volume * 2

    # Volume trend
    vol_sma5 = df['volume'].tail(5).mean()
    vol_sma20 = df['volume'].tail(20).mean()
    volume_increasing = vol_sma5 > vol_sma20

    # Climax volume (extreme volume with reversal potential)
    climax = current_volume > avg_volume * 3

    return {
        'volume_spike': volume_spike,
        'volume_increasing': volume_increasing,
        'climax_volume': climax,
        'volume_ratio': round(current_volume / avg_volume, 2) if avg_volume > 0 else 1
    }


# ============== PATTERN ANALYSIS ==============

def analyze_all_patterns(df: pd.DataFrame) -> dict:
    """Run all pattern detection algorithms"""
    df_ind = add_all_indicators(df)

    # Candlestick patterns (last candle)
    last_idx = len(df) - 1

    doji = detect_doji(df)
    hammer = detect_hammer(df)
    inv_hammer = detect_inverted_hammer(df)
    engulfing = detect_engulfing(df)
    stars = detect_morning_evening_star(df)
    soldiers_crows = detect_three_soldiers_crows(df)

    candlestick_patterns = {
        'doji': bool(doji.iloc[-1]) if len(doji) > 0 else False,
        'hammer': bool(hammer.iloc[-1]) if len(hammer) > 0 else False,
        'inverted_hammer': bool(inv_hammer.iloc[-1]) if len(inv_hammer) > 0 else False,
        'bullish_engulfing': bool(engulfing['bullish_engulfing'].iloc[-1]) if len(engulfing) > 0 else False,
        'bearish_engulfing': bool(engulfing['bearish_engulfing'].iloc[-1]) if len(engulfing) > 0 else False,
        'morning_star': bool(stars['morning_star'].iloc[-1]) if len(stars) > 0 else False,
        'evening_star': bool(stars['evening_star'].iloc[-1]) if len(stars) > 0 else False,
        'three_white_soldiers': bool(soldiers_crows['three_white_soldiers'].iloc[-1]) if len(soldiers_crows) > 0 else False,
        'three_black_crows': bool(soldiers_crows['three_black_crows'].iloc[-1]) if len(soldiers_crows) > 0 else False,
    }

    # Chart patterns
    trend = detect_trend(df)
    sr_zones = detect_support_resistance_zones(df)

    # Momentum
    divergence = detect_momentum_divergence(df_ind)

    # Volume
    volume_patterns = detect_volume_patterns(df)

    # Calculate overall signal
    bullish_signals = sum([
        candlestick_patterns['hammer'],
        candlestick_patterns['bullish_engulfing'],
        candlestick_patterns['morning_star'],
        candlestick_patterns['three_white_soldiers'],
        divergence['bullish_divergence'],
        'UPTREND' in trend,
    ])

    bearish_signals = sum([
        candlestick_patterns['inverted_hammer'],
        candlestick_patterns['bearish_engulfing'],
        candlestick_patterns['evening_star'],
        candlestick_patterns['three_black_crows'],
        divergence['bearish_divergence'],
        'DOWNTREND' in trend,
    ])

    if bullish_signals > bearish_signals + 1:
        overall = 'BULLISH'
    elif bearish_signals > bullish_signals + 1:
        overall = 'BEARISH'
    else:
        overall = 'NEUTRAL'

    return {
        'candlestick': candlestick_patterns,
        'trend': trend,
        'support_resistance': sr_zones,
        'divergence': divergence,
        'volume': volume_patterns,
        'overall_signal': overall,
        'bullish_count': bullish_signals,
        'bearish_count': bearish_signals
    }


def create_pattern_chart(df: pd.DataFrame, patterns: dict) -> go.Figure:
    """Create candlestick chart with pattern annotations"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=('Price', 'RSI', 'Volume')
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df['datetime'] if 'datetime' in df.columns else df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='Price'
        ),
        row=1, col=1
    )

    # Add support/resistance lines
    sr = patterns.get('support_resistance', {})
    for support in sr.get('support', []):
        fig.add_hline(y=support['level'], line_dash="dash", line_color="green",
                     annotation_text=f"Support ({support['strength']} touches)",
                     row=1, col=1)
    for resistance in sr.get('resistance', []):
        fig.add_hline(y=resistance['level'], line_dash="dash", line_color="red",
                     annotation_text=f"Resistance ({resistance['strength']} touches)",
                     row=1, col=1)

    # RSI
    if 'rsi' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['datetime'] if 'datetime' in df.columns else df.index,
                      y=df['rsi'], name='RSI', line=dict(color='purple')),
            row=2, col=1
        )
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    # Volume
    colors = ['green' if row['close'] >= row['open'] else 'red' for _, row in df.iterrows()]
    fig.add_trace(
        go.Bar(x=df['datetime'] if 'datetime' in df.columns else df.index,
               y=df['volume'], name='Volume', marker_color=colors),
        row=3, col=1
    )

    fig.update_layout(
        height=700,
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        showlegend=False,
        margin=dict(l=50, r=50, t=30, b=30)
    )

    return fig


# ============== MAIN DASHBOARD ==============

def main():
    # Header
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.title("🎯 Pattern Trading Dashboard")
    with col2:
        if st.button("🔄 Refresh"):
            st.rerun()
    with col3:
        if st.button("📥 Update Data"):
            with st.spinner("Updating..."):
                for coin in ['btc', 'eth', 'xrp']:
                    update_data(coin, '1h')
            st.success("Updated!")

    # Live prices
    prices = get_all_live_prices()
    price_cols = st.columns(3)
    for i, (coin, data) in enumerate(prices.items()):
        if data:
            with price_cols[i]:
                change = "🟢" if data['change_24h'] >= 0 else "🔴"
                st.metric(f"{coin.upper()}", f"${data['price']:,.2f}", f"{change} {data['change_24h']:+.2f}%")

    st.markdown("---")

    # Coin selection
    col1, col2 = st.columns([1, 1])
    with col1:
        selected_coin = st.selectbox("Coin", ['btc', 'eth', 'xrp'], format_func=str.upper)
    with col2:
        selected_interval = st.selectbox("Timeframe", ['1h', '15m', '5m'])

    # Load data
    df = load_candle_data(selected_coin, selected_interval)

    if df.empty:
        st.error("No data available. Click 'Update Data' to fetch.")
        return

    df_with_ind = add_all_indicators(df)

    # Analyze patterns
    patterns = analyze_all_patterns(df_with_ind)

    # Main signal display
    st.markdown("---")

    signal = patterns['overall_signal']
    if signal == 'BULLISH':
        st.markdown(f"""
        <div class="pattern-bullish">
            <div class="big-signal">🟢 BULLISH</div>
            <p style="text-align:center;">{patterns['bullish_count']} bullish vs {patterns['bearish_count']} bearish patterns detected</p>
        </div>
        """, unsafe_allow_html=True)
    elif signal == 'BEARISH':
        st.markdown(f"""
        <div class="pattern-bearish">
            <div class="big-signal">🔴 BEARISH</div>
            <p style="text-align:center;">{patterns['bearish_count']} bearish vs {patterns['bullish_count']} bullish patterns detected</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="pattern-neutral">
            <div class="big-signal">🟡 NEUTRAL</div>
            <p style="text-align:center;">No clear direction - {patterns['bullish_count']} bullish, {patterns['bearish_count']} bearish</p>
        </div>
        """, unsafe_allow_html=True)

    # Chart
    st.markdown("---")
    chart_df = df_with_ind.tail(100)
    fig = create_pattern_chart(chart_df, patterns)
    st.plotly_chart(fig, use_container_width=True)

    # Pattern details
    st.markdown("---")
    st.subheader("📊 Pattern Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(["Candlestick Patterns", "Trend & S/R", "Volume & Momentum", "Time Patterns"])

    with tab1:
        st.write("**Detected Candlestick Patterns:**")

        cp = patterns['candlestick']
        pattern_list = []

        if cp['doji']:
            pattern_list.append(("Doji", "⚪", "Indecision - potential reversal"))
        if cp['hammer']:
            pattern_list.append(("Hammer", "🟢", "Bullish reversal signal"))
        if cp['inverted_hammer']:
            pattern_list.append(("Inverted Hammer", "🟡", "Potential reversal (confirm direction)"))
        if cp['bullish_engulfing']:
            pattern_list.append(("Bullish Engulfing", "🟢", "Strong bullish reversal"))
        if cp['bearish_engulfing']:
            pattern_list.append(("Bearish Engulfing", "🔴", "Strong bearish reversal"))
        if cp['morning_star']:
            pattern_list.append(("Morning Star", "🟢", "Bullish reversal (3-candle pattern)"))
        if cp['evening_star']:
            pattern_list.append(("Evening Star", "🔴", "Bearish reversal (3-candle pattern)"))
        if cp['three_white_soldiers']:
            pattern_list.append(("Three White Soldiers", "🟢", "Strong bullish continuation"))
        if cp['three_black_crows']:
            pattern_list.append(("Three Black Crows", "🔴", "Strong bearish continuation"))

        if pattern_list:
            for name, icon, desc in pattern_list:
                st.write(f"{icon} **{name}**: {desc}")
        else:
            st.info("No significant candlestick patterns detected on current candle")

    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            st.write("**Current Trend:**")
            trend = patterns['trend']
            if 'UP' in trend:
                st.success(f"📈 {trend}")
            elif 'DOWN' in trend:
                st.error(f"📉 {trend}")
            else:
                st.info(f"➡️ {trend}")

        with col2:
            st.write("**Support & Resistance:**")
            sr = patterns['support_resistance']

            for r in sr.get('resistance', []):
                st.write(f"🔴 Resistance: ${r['level']:,.2f} ({r['strength']} touches)")

            current = df['close'].iloc[-1]
            st.write(f"📍 **Current: ${current:,.2f}**")

            for s in sr.get('support', []):
                st.write(f"🟢 Support: ${s['level']:,.2f} ({s['strength']} touches)")

    with tab3:
        col1, col2 = st.columns(2)

        with col1:
            st.write("**Volume Analysis:**")
            vol = patterns['volume']
            st.metric("Volume Ratio", f"{vol.get('volume_ratio', 1)}x average")

            if vol.get('volume_spike'):
                st.warning("⚠️ Volume Spike Detected!")
            if vol.get('climax_volume'):
                st.error("🔥 Climax Volume - Potential Reversal!")
            if vol.get('volume_increasing'):
                st.success("📈 Volume Trend: Increasing")
            else:
                st.info("📉 Volume Trend: Decreasing")

        with col2:
            st.write("**Momentum Divergence:**")
            div = patterns['divergence']

            if div.get('bullish_divergence'):
                st.success("🟢 Bullish Divergence - Price falling but RSI rising")
            elif div.get('bearish_divergence'):
                st.error("🔴 Bearish Divergence - Price rising but RSI falling")
            else:
                st.info("No divergence detected")

    with tab4:
        st.write("**Day/Time Pattern Analysis:**")

        time_patterns = analyze_time_patterns(df)

        # Current time pattern
        now = datetime.now()
        day = now.strftime('%A')
        time = now.strftime('%H:00')

        current_pattern = time_patterns[(time_patterns['day_of_week'] == day) & (time_patterns['time'] == time)]

        if not current_pattern.empty:
            p = current_pattern.iloc[0]
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Current Time", f"{day} {time}")
            with col2:
                st.metric("Win Rate", f"{p['win_rate']}%")
            with col3:
                st.metric("Direction", p['dominant_direction'])
            with col4:
                st.metric("Samples", p['total_count'])

        # Best upcoming patterns
        st.write("**Top Patterns for Next 24h:**")

        best = time_patterns[time_patterns['win_rate'] >= 55].nlargest(10, 'win_rate')
        if not best.empty:
            for _, p in best.head(5).iterrows():
                direction_icon = "🟢" if p['dominant_direction'] == 'BULLISH' else "🔴"
                st.write(f"{direction_icon} **{p['day_of_week']} {p['time']}**: {p['dominant_direction']} ({p['win_rate']}% win rate, {p['total_count']} samples)")

    # Footer
    st.markdown("---")
    st.caption(f"Data: {df['date_ny'].min()} to {df['date_ny'].max()} | {len(df):,} candles | Last update: {datetime.now().strftime('%H:%M:%S')}")


if __name__ == "__main__":
    main()
