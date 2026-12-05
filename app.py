import streamlit as st
from PIL import Image
from google import genai
from google.genai import types
import pandas as pd
import os
import json
import re
from datetime import datetime

# 1. Page Config
st.set_page_config(
    page_title="KBT KINGDOM — AI Scanner, Risk & Journal",
    page_icon="👑",
    layout="centered",
    initial_sidebar_state="collapsed"
)

HISTORY_FILE = "kbt_trade_history.csv"
ICON_FILE = "IMG-20261205-WA8365.jpg"

# 2. Custom Dark Cyber-Royal Styling
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top, #091e2c 0%, #05080f 55%, #030508 100%);
        color: #e6f7ff;
    }
    .kbt-header-card {
        background: linear-gradient(145deg, rgba(10, 32, 48, 0.92), rgba(6, 12, 22, 0.96));
        border: 1px solid rgba(0, 229, 255, 0.35);
        border-radius: 18px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 0 24px rgba(0, 212, 255, 0.14);
        margin-bottom: 14px;
    }
    .kbt-badge {
        display: inline-block;
        font-size: 11px;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #ffd166;
        background: rgba(255, 209, 102, 0.12);
        border: 1px solid rgba(255, 209, 102, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 6px;
        font-weight: 700;
    }
    .kbt-title {
        font-size: 26px;
        font-weight: 800;
        letter-spacing: 1.5px;
        background: linear-gradient(90deg, #ffffff, #38e8ff, #ffd166);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 2px 0;
    }
    .kbt-sub {
        font-size: 12px;
        color: #8ab4c9;
    }
    .kbt-console {
        background: #040911;
        border: 1px solid rgba(0, 229, 255, 0.3);
        border-left: 4px solid #00e5ff;
        border-radius: 12px;
        padding: 12px 14px;
        font-family: monospace;
        font-size: 12.5px;
        line-height: 1.55;
        color: #b8f2ff;
        margin: 10px 0 16px 0;
    }
    .pillar-box {
        background: rgba(8, 22, 36, 0.85);
        border: 1px solid rgba(56, 232, 255, 0.25);
        border-radius: 12px;
        padding: 10px 12px;
        font-size: 12.5px;
        margin-bottom: 10px;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00b4d8, #0077b6);
        color: white;
        font-weight: 700;
        border: 1px solid rgba(144, 224, 239, 0.5);
        border-radius: 12px;
        padding: 10px 16px;
    }
</style>
""", unsafe_allow_html=True)

# 3. Trade History Helper Functions
def load_history():
    columns = [
        "Timestamp", "Symbol", "Signal", "Entry", "Stop_Loss",
        "Take_Profit", "Positions", "Lot_Per_Pos", "Total_Risk_$",
        "Confidence_%", "Status", "Setup_Summary"
    ]
    if os.path.exists(HISTORY_FILE):
        try:
            df = pd.read_csv(HISTORY_FILE)
            for col in columns:
                if col not in df.columns:
                    df[col] = ""
            return df[columns]
        except Exception:
            return pd.DataFrame(columns=columns)
    return pd.DataFrame(columns=columns)

def save_trade_to_history(symbol, data, num_trades, lot_per_pos, total_risk_usd):
    df = load_history()
    new_row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Symbol": symbol,
        "Signal": data.get("signal", "NO TRADE"),
        "Entry": str(data.get("entry", "")),
        "Stop_Loss": str(data.get("stop_loss", "")),
        "Take_Profit": str(data.get("take_profit", "")),
        "Positions": num_trades,
        "Lot_Per_Pos": lot_per_pos,
        "Total_Risk_$": round(total_risk_usd, 2),
        "Confidence_%": data.get("confidence", 0),
        "Status": "PENDING",
        "Setup_Summary": " | ".join(data.get("setup_reasons", []))
    }
    df = pd.concat([pd.DataFrame([new_row]), df], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)

# 4. Risk & Multi-Position Lot Calculation
def parse_price(val):
    if val is None:
        return None
    cleaned = re.sub(r"[^0-9.]", "", str(val))
    try:
        return float(cleaned)
    except ValueError:
        return None

def calculate_risk_plan(balance, risk_pct, daily_loss_pct, num_positions, entry_str, sl_str, tp_str, symbol):
    total_risk_usd = balance * (risk_pct / 100.0)
    daily_limit_usd = balance * (daily_loss_pct / 100.0)
    risk_per_pos_usd = total_risk_usd / max(1, num_positions)

    entry_p = parse_price(entry_str)
    sl_p = parse_price(sl_str)
    tp_p = parse_price(tp_str)

    price_dist = abs(entry_p - sl_p) if (entry_p is not None and sl_p is not None) else None

    sym_upper = symbol.upper()
    if "XAU" in sym_upper or "GOLD" in sym_upper:
        pip_val_per_lot_per_unit = 100.0
    elif "XAG" in sym_upper or "SILVER" in sym_upper:
        pip_val_per_lot_per_unit = 5000.0
    elif "JPY" in sym_upper:
        pip_val_per_lot_per_unit = 1000.0
    elif any(idx in sym_upper for idx in ["US30", "NAS100", "SPX", "GER40", "BTC"]):
        pip_val_per_lot_per_unit = 1.0
    else:
        pip_val_per_lot_per_unit = 100000.0

    if price_dist and price_dist > 0:
        raw_lot_per_pos = risk_per_pos_usd / (price_dist * pip_val_per_lot_per_unit)
        lot_per_pos = max(0.01, round(raw_lot_per_pos, 2))
    else:
        lot_per_pos = 0.01

    rr_ratio = None
    if entry_p is not None and sl_p is not None and tp_p is not None and price_dist and price_dist > 0:
        reward_dist = abs(tp_p - entry_p)
        rr_ratio = round(reward_dist / price_dist, 2)

    return {
        "total_risk_usd": round(total_risk_usd, 2),
        "daily_limit_usd": round(daily_limit_usd, 2),
        "risk_per_pos_usd": round(risk_per_pos_usd, 2),
        "lot_per_pos": lot_per_pos,
        "total_lots": round(lot_per_pos * num_positions, 2),
        "price_dist": round(price_dist, 5) if price_dist else None,
        "rr_ratio": rr_ratio,
        "entry_p": entry_p,
        "sl_p": sl_p,
        "tp_p": tp_p
    }

# Session State Initialization
for k, v in {
    "symbol": "XAUUSD",
    "balance": 1000.0,
    "risk_pct": 1.5,
    "daily_loss_pct": 4.0,
    "num_trades": 3,
    "exec_mode": "BOTH",
    "regime_mode": "AUTO-ADAPT (Bullish / Bearish / Sideways)",
    "console_lines": [
        "> KBT KINGDOM ENGINE STANDBY",
        "> 5-PILLAR ROBOT GUARDRAILS + MULTI-POSITION RISK ACTIVE",
        "> READY FOR MULTI-TIMEFRAME CHART INPUT"
    ]
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Hero Banner & Icon
st.markdown("""
<div class="kbt-header-card">
    <div class="kbt-badge">⚡ Powered by KBT KINGDOM</div>
    <div class="kbt-title">KBT KINGDOM AI</div>
    <div class="kbt-sub">Multi-Timeframe SMC/ICT • Risk & Multi-Position Engine • Live News & Journal</div>
</div>
""", unsafe_allow_html=True)

c_left, c_mid, c_right = st.columns([1, 1.3, 1])
with c_mid:
    try:
        st.image(ICON_FILE, use_container_width=True)
    except Exception:
        st.info(f"Upload `{ICON_FILE}` to display the KBT mascot.")

tab_scanner, tab_history = st.tabs(["📡 KBT AI Scanner & Risk", "📜 Trade History & CSV"])

SYSTEM_PROMPT = """
You are KBT KINGDOM AI, an institutional trading analyst strictly trained in Smart Money Concepts (SMC), ICT, Support & Resistance, Liquidity & Liquidity Sweeps, Risk Management, and real-time Fundamental Analysis.
Reject any non-trading requests.
Use Google Search to check today's breaking economic news, central bank updates, and high-impact economic calendar events affecting the requested symbol.

Examine all uploaded timeframe charts together (HTF bias -> MTF structure/PD arrays -> LTF sweep/entry) along with live fundamental news and the trader's risk/position parameters.
Respond ONLY with valid JSON in this exact structure:
```json
{
  "signal": "BUY" or "SELL" or "NO TRADE",
  "market_condition": "BULLISH" or "BEARISH" or "SIDEWAYS",
  "entry": "0.0000",
  "stop_loss": "0.0000",
  "take_profit": "0.0000",
  "confidence": 85,
  "fundamental_news": "Concise summary of today's live fundamental news and event risk for the pair.",
  "risk_management_note": "How SL/TP protects against bad trades, secures profits, and respects daily risk.",
  "setup_reasons": [
    "HTF & MTF Market Structure / Support-Resistance alignment",
    "Liquidity sweep & PD array (Order Block / FVG / OTE) confirmation",
    "Risk/reward & fundamental news alignment"
  ]
}
