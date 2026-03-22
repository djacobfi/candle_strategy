#!/bin/bash

# Crypto Trading Dashboard Startup Script
echo "=================================="
echo "  Crypto Trading Dashboard"
echo "=================================="
echo ""

cd "$(dirname "$0")"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

# Check if we need to fetch historical data
if [ ! -f "binance_btc_1h_candles.csv" ] || [ "$(wc -l < binance_btc_1h_candles.csv)" -lt 1000 ]; then
    echo ""
    echo "Fetching 4 years of historical data..."
    echo "This may take several minutes..."
    python3 data_fetcher.py
fi

echo ""
echo "Starting dashboard..."
echo "Dashboard will open at http://localhost:8501"
echo ""

streamlit run dashboard.py --server.headless true
