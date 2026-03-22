"""
Trading Dashboard - Comprehensive crypto trading analysis dashboard
Built with Streamlit for user-friendly interaction
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import time
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_fetcher import (
    get_live_price, get_all_live_prices, update_data,
    load_existing_data, fetch_all_data, SYMBOLS
)
from pattern_analyzer import (
    load_candle_data, analyze_time_patterns, analyze_alternating_patterns,
    get_current_recommendation, get_upcoming_opportunities,
    find_high_confidence_patterns, get_pattern_history, analyze_failure_distribution,
    get_pattern_summary
)
from strategies import (
    add_all_indicators, get_strategy_summary, get_combined_signal,
    generate_trade_setup, Signal
)

# Page config
st.set_page_config(
    page_title="Crypto Trading Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for compact design
st.markdown("""
<style>
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
        max-width: 100%;
    }
    .stMetric {
        background-color: #1E1E1E;
        padding: 10px;
        border-radius: 5px;
    }
    .signal-buy {
        background-color: #0E5C3A;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    .signal-sell {
        background-color: #5C0E0E;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    .signal-hold {
        background-color: #3D3D3D;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    h1 {
        font-size: 1.5rem !important;
        margin-bottom: 0.5rem !important;
    }
    .css-1d391kg {
        padding-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'last_update' not in st.session_state:
    st.session_state.last_update = None
if 'live_prices' not in st.session_state:
    st.session_state.live_prices = {}
if 'selected_coin' not in st.session_state:
    st.session_state.selected_coin = 'btc'
if 'selected_interval' not in st.session_state:
    st.session_state.selected_interval = '1h'


def create_candlestick_chart(df: pd.DataFrame, title: str, height: int = 400) -> go.Figure:
    """Create a candlestick chart with volume"""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3]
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

    # Add moving averages if available
    if 'sma_20' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['datetime'] if 'datetime' in df.columns else df.index,
                      y=df['sma_20'], name='SMA 20', line=dict(color='orange', width=1)),
            row=1, col=1
        )
    if 'sma_50' in df.columns:
        fig.add_trace(
            go.Scatter(x=df['datetime'] if 'datetime' in df.columns else df.index,
                      y=df['sma_50'], name='SMA 50', line=dict(color='blue', width=1)),
            row=1, col=1
        )

    # Volume
    colors = ['green' if row['close'] >= row['open'] else 'red' for _, row in df.iterrows()]
    fig.add_trace(
        go.Bar(
            x=df['datetime'] if 'datetime' in df.columns else df.index,
            y=df['volume'],
            name='Volume',
            marker_color=colors
        ),
        row=2, col=1
    )

    fig.update_layout(
        title=title,
        height=height,
        xaxis_rangeslider_visible=False,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=50, t=50, b=30),
        template='plotly_dark'
    )

    return fig


def create_pattern_heatmap(patterns_df: pd.DataFrame) -> go.Figure:
    """Create a heatmap showing win rates by day and time"""
    # Pivot the data
    pivot = patterns_df.pivot(index='time', columns='day_of_week', values='win_rate')

    # Order days correctly
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot = pivot.reindex(columns=[d for d in day_order if d in pivot.columns])

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale='RdYlGn',
        zmin=40,
        zmax=70,
        text=np.round(pivot.values, 1),
        texttemplate='%{text}%',
        textfont={"size": 10},
        hovertemplate='%{x} %{y}: %{z:.1f}% win rate<extra></extra>'
    ))

    fig.update_layout(
        title='Pattern Win Rate by Day & Time',
        height=400,
        template='plotly_dark',
        margin=dict(l=60, r=30, t=50, b=30)
    )

    return fig


def create_signal_indicator(signal: str, confidence: float) -> str:
    """Create HTML for signal indicator"""
    if 'BUY' in signal:
        color_class = 'signal-buy'
        icon = '🟢'
    elif 'SELL' in signal:
        color_class = 'signal-sell'
        icon = '🔴'
    else:
        color_class = 'signal-hold'
        icon = '🟡'

    return f"""
    <div class="{color_class}">
        <h2 style="margin:0;">{icon} {signal}</h2>
        <p style="margin:5px 0 0 0;">Confidence: {confidence:.0f}%</p>
    </div>
    """


def display_trade_action(recommendation: dict, strategy: dict):
    """Display what action to take"""
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Pattern-Based Signal")
        if recommendation['recommendation'] in ['BUY', 'SELL']:
            st.markdown(create_signal_indicator(
                recommendation['recommendation'],
                recommendation['confidence']
            ), unsafe_allow_html=True)
            st.caption(recommendation['reasoning'])
        else:
            st.info(f"⏳ {recommendation['reasoning']}")

    with col2:
        st.subheader("📈 Strategy Signal")
        st.markdown(create_signal_indicator(
            strategy['signal'],
            strategy['confidence']
        ), unsafe_allow_html=True)
        st.caption(strategy['reasoning'])


def display_trade_setup(setup: dict, current_price: float):
    """Display the trade setup in an easy-to-understand format"""
    st.subheader("💰 Trade Setup")

    if setup['action'] == 'HOLD':
        st.warning("No trade setup available. Wait for a clearer signal.")
        return

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Entry Price", f"${setup['entry']:,.2f}")

    with col2:
        stop_diff = abs(setup['entry'] - setup['stop_loss'])
        stop_pct = (stop_diff / setup['entry']) * 100
        st.metric("Stop Loss", f"${setup['stop_loss']:,.2f}", f"-{stop_pct:.1f}%")

    with col3:
        tp_diff = abs(setup['take_profit'] - setup['entry'])
        tp_pct = (tp_diff / setup['entry']) * 100
        st.metric("Take Profit", f"${setup['take_profit']:,.2f}", f"+{tp_pct:.1f}%")

    with col4:
        st.metric("Risk/Reward", f"{setup['risk_reward']:.1f}:1")

    # Visual representation
    if 'BUY' in setup['action']:
        st.success(f"""
        **What to do:**
        1. **BUY** at ${setup['entry']:,.2f}
        2. Set **Stop Loss** at ${setup['stop_loss']:,.2f} (exit if price drops here)
        3. Set **Take Profit** at ${setup['take_profit']:,.2f} (exit with profit here)
        """)
    elif 'SELL' in setup['action']:
        st.error(f"""
        **What to do:**
        1. **SELL/SHORT** at ${setup['entry']:,.2f}
        2. Set **Stop Loss** at ${setup['stop_loss']:,.2f} (exit if price rises here)
        3. Set **Take Profit** at ${setup['take_profit']:,.2f} (exit with profit here)
        """)


def display_upcoming_opportunities(opportunities: list):
    """Display upcoming high-probability opportunities"""
    st.subheader("🎯 Upcoming Opportunities (Next 24h)")

    if not opportunities:
        st.info("No high-confidence opportunities in the next 24 hours.")
        return

    for opp in opportunities[:5]:
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

        with col1:
            st.write(f"**{opp['day_of_week']} {opp['time']}**")

        with col2:
            if opp['direction'] == 'BULLISH':
                st.success(f"🟢 {opp['direction']}")
            else:
                st.error(f"🔴 {opp['direction']}")

        with col3:
            st.write(f"Win: {opp['win_rate']}%")

        with col4:
            st.write(f"In {opp['hours_from_now']}h")


def display_pattern_details(df: pd.DataFrame, patterns_df: pd.DataFrame, day: str, time: str):
    """Display detailed pattern analysis when clicked"""
    pattern = patterns_df[(patterns_df['day_of_week'] == day) & (patterns_df['time'] == time)]

    if pattern.empty:
        st.warning("No pattern data available")
        return

    p = pattern.iloc[0]

    st.subheader(f"Pattern Details: {day} {time}")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Samples", p['total_count'])
    with col2:
        st.metric("Bullish Count", p['bullish_count'], f"{p['bullish_rate']}%")
    with col3:
        st.metric("Bearish Count", p['bearish_count'], f"{p['bearish_rate']}%")
    with col4:
        st.metric("Win Rate", f"{p['win_rate']}%")

    # Historical chart
    history = get_pattern_history(df, day, time)

    if not history.empty:
        fig = go.Figure()

        # Color by bullish/bearish
        colors = ['green' if s == 'BULLISH' else 'red' for s in history['candle_status']]

        fig.add_trace(go.Bar(
            x=history['datetime'],
            y=history['price_change_pct'],
            marker_color=colors,
            name='Price Change %'
        ))

        fig.update_layout(
            title=f"Historical Performance: {day} {time}",
            xaxis_title="Date",
            yaxis_title="Price Change %",
            height=300,
            template='plotly_dark'
        )

        st.plotly_chart(fig, use_container_width=True)

        # Failure analysis
        failure_info = analyze_failure_distribution(df, day, time, p['dominant_direction'])

        st.write(f"**Failure Analysis:** {failure_info['failure_rate']}% failure rate")

        if failure_info['seasonal_distribution']:
            st.write("Failures by Season:", failure_info['seasonal_distribution'])


def main():
    # Compact header
    col_title, col_refresh, col_update = st.columns([4, 1, 1])

    with col_title:
        st.title("📈 Crypto Trading Dashboard")

    with col_refresh:
        if st.button("🔄 Refresh"):
            st.session_state.live_prices = get_all_live_prices()
            st.rerun()

    with col_update:
        if st.button("📥 Update Data"):
            with st.spinner("Updating candle data..."):
                for coin in ['btc', 'eth', 'xrp']:
                    for interval in ['1h', '15m', '5m', '1m']:
                        try:
                            update_data(coin, interval)
                        except Exception as e:
                            st.error(f"Error updating {coin} {interval}: {e}")
                st.success("Data updated!")
                st.rerun()

    # Live prices bar
    st.markdown("---")
    prices = get_all_live_prices()

    price_cols = st.columns(3)
    for i, (coin, data) in enumerate(prices.items()):
        if data:
            with price_cols[i]:
                change_color = "🟢" if data['change_24h'] >= 0 else "🔴"
                st.metric(
                    f"{coin.upper()}/USDT",
                    f"${data['price']:,.2f}",
                    f"{change_color} {data['change_24h']:+.2f}%"
                )

    st.markdown("---")

    # Coin and interval selection
    sel_col1, sel_col2 = st.columns([1, 1])

    with sel_col1:
        selected_coin = st.selectbox(
            "Select Coin",
            ['btc', 'eth', 'xrp'],
            format_func=lambda x: x.upper(),
            key='coin_selector'
        )

    with sel_col2:
        selected_interval = st.selectbox(
            "Select Timeframe",
            ['1h', '15m', '5m', '1m'],
            key='interval_selector'
        )

    # Load data
    df = load_candle_data(selected_coin, selected_interval)

    if df.empty:
        st.warning(f"No data available for {selected_coin.upper()} {selected_interval}. Click 'Update Data' to fetch.")
        return

    # Add indicators
    df_with_indicators = add_all_indicators(df)

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Trading Signals", "🔍 Pattern Analysis", "📈 Charts", "🎓 Strategy Guide"])

    with tab1:
        # Current recommendation
        patterns_df = analyze_time_patterns(df)
        recommendation = get_current_recommendation(patterns_df)
        strategy = get_strategy_summary(df_with_indicators)

        display_trade_action(recommendation, strategy)

        st.markdown("---")

        # Trade setup
        display_trade_setup(strategy['trade_setup'], prices.get(selected_coin, {}).get('price', 0))

        st.markdown("---")

        # Upcoming opportunities
        opportunities = get_upcoming_opportunities(patterns_df)
        display_upcoming_opportunities(opportunities)

        # Individual strategy breakdown
        st.markdown("---")
        st.subheader("📋 Strategy Breakdown")

        strat_cols = st.columns(4)
        for i, (name, sig) in enumerate(strategy['individual_signals'].items()):
            with strat_cols[i]:
                if 'BUY' in sig['signal']:
                    st.success(f"**{name.upper()}**\n{sig['signal']}")
                elif 'SELL' in sig['signal']:
                    st.error(f"**{name.upper()}**\n{sig['signal']}")
                else:
                    st.info(f"**{name.upper()}**\n{sig['signal']}")
                st.caption(sig['reasoning'][:100])

    with tab2:
        st.subheader("Pattern Analysis")

        # Pattern heatmap
        st.plotly_chart(create_pattern_heatmap(patterns_df), use_container_width=True)

        # High confidence patterns
        st.subheader("🏆 High Confidence Patterns (>60% win rate)")
        high_conf = find_high_confidence_patterns(patterns_df, min_win_rate=55, min_samples=50)

        if not high_conf.empty:
            for _, p in high_conf.head(10).iterrows():
                with st.expander(f"{p['day_of_week']} {p['time']} - {p['dominant_direction']} ({p['win_rate']}%)"):
                    display_pattern_details(df, patterns_df, p['day_of_week'], p['time'])
        else:
            st.info("No high confidence patterns found with current data. More historical data may reveal patterns.")

        # Alternating patterns
        st.subheader("🔄 Alternating Patterns")
        alt_patterns = analyze_alternating_patterns(df)

        if not alt_patterns.empty:
            reversal_patterns = alt_patterns[alt_patterns['dominant_pattern'] == 'REVERSAL'].nlargest(5, 'pattern_rate')
            if not reversal_patterns.empty:
                st.write("**Top Reversal Patterns** (tends to alternate direction each week)")
                st.dataframe(reversal_patterns[['day_of_week', 'time', 'reversal_rate', 'total_transitions']], use_container_width=True)

    with tab3:
        # Charts section
        st.subheader(f"{selected_coin.upper()} {selected_interval} Chart")

        # Main candlestick chart
        chart_df = df_with_indicators.tail(100)
        fig = create_candlestick_chart(chart_df, f"{selected_coin.upper()}/USDT")
        st.plotly_chart(fig, use_container_width=True)

        # RSI Chart
        col1, col2 = st.columns(2)

        with col1:
            if 'rsi' in chart_df.columns:
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(
                    x=chart_df['datetime'] if 'datetime' in chart_df.columns else chart_df.index,
                    y=chart_df['rsi'],
                    name='RSI',
                    line=dict(color='purple')
                ))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
                fig_rsi.update_layout(
                    title='RSI (14)',
                    height=250,
                    template='plotly_dark',
                    yaxis=dict(range=[0, 100])
                )
                st.plotly_chart(fig_rsi, use_container_width=True)

        with col2:
            if 'macd' in chart_df.columns:
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(
                    x=chart_df['datetime'] if 'datetime' in chart_df.columns else chart_df.index,
                    y=chart_df['macd'],
                    name='MACD',
                    line=dict(color='blue')
                ))
                fig_macd.add_trace(go.Scatter(
                    x=chart_df['datetime'] if 'datetime' in chart_df.columns else chart_df.index,
                    y=chart_df['macd_signal'],
                    name='Signal',
                    line=dict(color='orange')
                ))
                colors = ['green' if h >= 0 else 'red' for h in chart_df['macd_histogram']]
                fig_macd.add_trace(go.Bar(
                    x=chart_df['datetime'] if 'datetime' in chart_df.columns else chart_df.index,
                    y=chart_df['macd_histogram'],
                    name='Histogram',
                    marker_color=colors
                ))
                fig_macd.update_layout(
                    title='MACD',
                    height=250,
                    template='plotly_dark'
                )
                st.plotly_chart(fig_macd, use_container_width=True)

        # All three coins comparison
        st.subheader("📊 All Coins Overview")
        coin_cols = st.columns(3)

        for i, coin in enumerate(['btc', 'eth', 'xrp']):
            with coin_cols[i]:
                coin_df = load_candle_data(coin, '1h')
                if not coin_df.empty:
                    mini_df = coin_df.tail(50)
                    mini_fig = go.Figure(data=[go.Candlestick(
                        x=mini_df['datetime'] if 'datetime' in mini_df.columns else mini_df.index,
                        open=mini_df['open'],
                        high=mini_df['high'],
                        low=mini_df['low'],
                        close=mini_df['close']
                    )])
                    mini_fig.update_layout(
                        title=f"{coin.upper()}/USDT",
                        height=250,
                        xaxis_rangeslider_visible=False,
                        template='plotly_dark',
                        showlegend=False
                    )
                    st.plotly_chart(mini_fig, use_container_width=True)

    with tab4:
        st.subheader("🎓 Trading Strategy Guide")

        st.markdown("""
        ### Understanding the Signals

        This dashboard combines **two types of analysis** to help you make better trading decisions:

        ---

        #### 1. Pattern-Based Analysis
        This looks at historical patterns based on **day of week** and **time of day**.

        For example, if Bitcoin has been bullish 70% of the time on Thursdays at 3 PM over the past 4 years,
        the dashboard will show a BUY signal when it's Thursday 3 PM.

        **How to use:**
        - Look for patterns with **>60% win rate** and **sufficient samples** (at least 10+)
        - The heatmap shows you the best times to trade
        - Green = more bullish, Red = more bearish

        ---

        #### 2. Technical Strategy Analysis
        This uses proven technical indicators:

        **RSI (Relative Strength Index)**
        - Below 30 = Oversold (potential BUY)
        - Above 70 = Overbought (potential SELL)

        **MACD (Moving Average Convergence Divergence)**
        - When MACD crosses above signal line = BUY
        - When MACD crosses below signal line = SELL

        **Moving Averages**
        - Price above moving averages = Bullish trend
        - Price below moving averages = Bearish trend
        - Golden Cross (fast MA crosses above slow) = Strong BUY

        **Bollinger Bands**
        - Price at lower band = Oversold, potential bounce
        - Price at upper band = Overbought, potential pullback

        ---

        ### Trade Setup Explained

        When you get a signal, the dashboard provides:

        - **Entry Price**: The price to enter the trade
        - **Stop Loss**: Exit here if the trade goes against you (limits your loss)
        - **Take Profit**: Exit here to secure your profit
        - **Risk/Reward**: How much you can win vs how much you risk
            - 2:1 means you can win 2x what you risk
            - Always aim for at least 1.5:1 or higher

        ---

        ### Best Practices

        1. **Never trade with money you can't afford to lose**
        2. **Always use stop losses** - they protect you from big losses
        3. **Start small** - test strategies with small amounts first
        4. **Don't chase** - if you miss an entry, wait for the next opportunity
        5. **Multiple confirmations** - the best trades have both pattern AND strategy signals aligned

        ---

        ### Signal Confidence

        - **>70% confidence**: Strong signal, higher probability
        - **50-70% confidence**: Moderate signal, proceed with caution
        - **<50% confidence**: Weak signal, better to wait

        """)

    # Footer with data info
    st.markdown("---")
    st.caption(f"""
    Data: {df['date_ny'].min()} to {df['date_ny'].max()} |
    Total Candles: {len(df):,} |
    Last Update: {datetime.now().strftime('%Y-%m-%d %H:%M')}
    """)


if __name__ == "__main__":
    main()
