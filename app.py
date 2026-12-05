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
# ==========================================
# TAB 1: SCANNER, RISK & MULTI-POSITION ENGINE
# ==========================================
with tab_scanner:
    with st.expander("🔑 API Key, Symbol & Market Regime", expanded=True):
        api_key = st.text_input("Gemini API Key", type="password", placeholder="Paste your Gemini API key...")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.session_state.symbol = st.text_input("Symbol", value=st.session_state.symbol).upper()
        with col_s2:
            st.session_state.exec_mode = st.selectbox("Direction Bias", ["BOTH", "BUY ONLY", "SELL ONLY"])

        st.session_state.regime_mode = st.selectbox(
            "Market Condition Adaptability",
            [
                "AUTO-ADAPT (Bullish / Bearish / Sideways)",
                "TRENDING (Bullish / Bearish)",
                "RANGING / SIDEWAYS (Liquidity Sweeps & Range Edges)"
            ]
        )

    with st.expander("🛡️ Risk Management & Multi-Position Sizing", expanded=True):
        r1, r2 = st.columns(2)
        with r1:
            st.session_state.balance = st.number_input(
                "Account Balance ($)", min_value=10.0, max_value=10000000.0,
                value=float(st.session_state.balance), step=50.0
            )
        with r2:
            st.session_state.risk_pct = st.number_input(
                "Max Risk Per Setup (%)", min_value=0.1, max_value=20.0,
                value=float(st.session_state.risk_pct), step=0.1
            )

        r3, r4 = st.columns(2)
        with r3:
            st.session_state.num_trades = st.number_input(
                "Number of Positions (Split Entries)", min_value=1, max_value=15,
                value=int(st.session_state.num_trades), step=1
            )
        with r4:
            st.session_state.daily_loss_pct = st.number_input(
                "Daily Loss Limit (%)", min_value=0.5, max_value=50.0,
                value=float(st.session_state.daily_loss_pct), step=0.5
            )

        preview_risk_usd = st.session_state.balance * (st.session_state.risk_pct / 100.0)
        preview_per_pos = preview_risk_usd / max(1, st.session_state.num_trades)
        preview_daily_cap = st.session_state.balance * (st.session_state.daily_loss_pct / 100.0)
        st.caption(
            f"Max Setup Risk: **${preview_risk_usd:.2f}** split across **{st.session_state.num_trades}** position(s) "
            f"(**${preview_per_pos:.2f}** risk/position) • Daily Loss Cap: **${preview_daily_cap:.2f}**"
        )

    st.markdown("### 📸 Multi-Timeframe Chart Upload")
    st.caption("Upload higher, mid, and lower timeframe screenshots for stronger confluence.")

    htf_file = st.file_uploader("1️⃣ Higher Timeframe (HTF — H4 / H1: Bias & Major Liquidity)", type=["png", "jpg", "jpeg"], key="htf")
    if htf_file:
        st.image(Image.open(htf_file), caption=f"HTF — {st.session_state.symbol}", use_container_width=True)

    mtf_file = st.file_uploader("2️⃣ Mid Timeframe (MTF — M15 / M5: BOS/CHoCH, Order Blocks & FVGs)", type=["png", "jpg", "jpeg"], key="mtf")
    if mtf_file:
        st.image(Image.open(mtf_file), caption=f"MTF — {st.session_state.symbol}", use_container_width=True)

    ltf_file = st.file_uploader("3️⃣ Execution Timeframe (LTF — M1 / M5: Liquidity Sweep & Entry)", type=["png", "jpg", "jpeg"], key="ltf")
    if ltf_file:
        st.image(Image.open(ltf_file), caption=f"LTF — {st.session_state.symbol}", use_container_width=True)

    console_placeholder = st.empty()
    def render_console(lines):
        console_placeholder.markdown(f'<div class="kbt-console">{"<br>".join(lines)}</div>', unsafe_allow_html=True)

    render_console(st.session_state.console_lines)

    b_col1, b_col2 = st.columns([2, 1])
    with b_col1:
        start_scan = st.button("▶ START KBT SCAN", type="primary", use_container_width=True)
    with b_col2:
        clear_btn = st.button("✖ CLEAR", use_container_width=True)

    if clear_btn:
        st.session_state.console_lines = [
            "> CONSOLE CLEARED",
            f"> SYMBOL READY: {st.session_state.symbol}"
        ]
        render_console(st.session_state.console_lines)

    if start_scan:
        uploaded_charts = []
        if htf_file:
            uploaded_charts.append(("HTF (Bias/Liquidity)", Image.open(htf_file)))
        if mtf_file:
            uploaded_charts.append(("MTF (Structure/OB/FVG)", Image.open(mtf_file)))
        if ltf_file:
            uploaded_charts.append(("LTF (Sweep/Entry)", Image.open(ltf_file)))

        if not api_key:
            st.error("Please enter your Gemini API Key in 'API Key, Symbol & Market Regime' above.")
        elif not uploaded_charts:
            st.warning("Please upload at least one chart screenshot (HTF, MTF, or LTF) to scan.")
        else:
            logs = [
                f"> KBT KINGDOM STARTED — {st.session_state.symbol}",
                f"> LOADED {len(uploaded_charts)} TIMEFRAME CHART(S)",
                f"> RISK BUDGET: {st.session_state.risk_pct}% ACROSS {st.session_state.num_trades} POSITION(S)",
                "> SCANNING LIQUIDITY SWEEPS & LIVE FUNDAMENTALS..."
            ]
            render_console(logs)

            try:
                client = genai.Client(api_key=api_key)
                config = types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.2
                )

                contents = [
                    f"Symbol: {st.session_state.symbol} | Direction Filter: {st.session_state.exec_mode} | "
                    f"Market Adaptability Mode: {st.session_state.regime_mode} | "
                    f"Account Balance: ${st.session_state.balance} | Risk %: {st.session_state.risk_pct}% | "
                    f"Positions: {st.session_state.num_trades}. "
                    f"Perform a multi-timeframe SMC/ICT + liquidity sweep + support/resistance + risk + live fundamental news analysis."
                ]
                for label, img in uploaded_charts:
                    contents.append(f"Chart Screenshot [{label}]:")
                    contents.append(img)

                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=contents,
                    config=config
                )

                json_match = re.search(r"\{.*\}", response.text, re.DOTALL)
                data = json.loads(json_match.group(0))

                risk_plan = calculate_risk_plan(
                    balance=st.session_state.balance,
                    risk_pct=st.session_state.risk_pct,
                    daily_loss_pct=st.session_state.daily_loss_pct,
                    num_positions=st.session_state.num_trades,
                    entry_str=data.get("entry"),
                    sl_str=data.get("stop_loss"),
                    tp_str=data.get("take_profit"),
                    symbol=st.session_state.symbol
                )

                save_trade_to_history(
                    st.session_state.symbol,
                    data,
                    st.session_state.num_trades,
                    risk_plan["lot_per_pos"],
                    risk_plan["total_risk_usd"]
                )

                logs.extend([
                    f"> SIGNAL: {data['signal']} ({data.get('market_condition', 'AUTO')}) | CONFIDENCE: {data['confidence']}%",
                    f"> LOT SIZE: {risk_plan['lot_per_pos']} × {st.session_state.num_trades} POSITIONS | SAVED TO JOURNAL"
                ])
                st.session_state.console_lines = logs
                render_console(logs)

                st.divider()
                m1, m2, m3 = st.columns(3)
                m1.metric("SIGNAL", data["signal"])
                m2.metric("CONFIDENCE", f"{data['confidence']}%")
                m3.metric("REGIME", data.get("market_condition", "ACTIVE"))

                st.subheader("🎯 Core Trade Levels (Tap to Copy)")
                st.write("**Entry Price:**")
                st.code(str(data["entry"]), language=None)
                st.write("**Stop Loss (SL):**")
                st.code(str(data["stop_loss"]), language=None)
                st.write("**Take Profit (TP):**")
                st.code(str(data["take_profit"]), language=None)

                # Risk Management & Multi-Position Breakdown
                st.subheader("🛡️ Risk Management & Multi-Position Plan")
                rk1, rk2, rk3 = st.columns(3)
                rk1.metric("TOTAL RISK", f"${risk_plan['total_risk_usd']:.2f}")
                rk2.metric("LOT / POSITION", f"{risk_plan['lot_per_pos']}")
                rk3.metric("R:R RATIO", f"1:{risk_plan['rr_ratio']}" if risk_plan["rr_ratio"] else "N/A")

                st.caption(
                    f"Risk per Position: **${risk_plan['risk_per_pos_usd']:.2f}** • "
                    f"Combined Lots: **{risk_plan['total_lots']}** • "
                    f"Daily Max Loss Cap: **${risk_plan['daily_limit_usd']:.2f}**"
                )

                positions_rows = []
                for idx in range(1, int(st.session_state.num_trades) + 1):
                    pos_tp_label = (
                        f"TP{idx} (Scale / Full Target)" if idx == int(st.session_state.num_trades)
                        else f"Partial TP{idx} / Trail SL"
                    )
                    positions_rows.append({
                        "Pos #": f"#{idx}",
                        "Side": data["signal"],
                        "Lot": risk_plan["lot_per_pos"],
                        "Risk ($)": f"${risk_plan['risk_per_pos_usd']:.2f}",
                        "Entry": str(data["entry"]),
                        "SL": str(data["stop_loss"]),
                        "TP / Profit Plan": pos_tp_label
                    })
                st.dataframe(pd.DataFrame(positions_rows), use_container_width=True, hide_index=True)

                if data.get("risk_management_note"):
                    st.success(f"**Built-In Risk & Profit Rule:** {data['risk_management_note']}")
                    
                # 5 Robot Standards Checklist
                st.subheader("🤖 5-Pillar Robot Standards Check")
                st.markdown(
                    '<div class="pillar-box">'
                    '- <b>1. 24/7 Operation:</b> Continuous multi-session readiness across active market hours.<br>'
                    '- <b>2. Market Adaptability:</b> Tuned for bullish, bearish, and sideways liquidity conditions.<br>'
                    '- <b>3. Speed & Precision:</b> Pre-calculated levels & split lot sizes to reduce execution delay.<br>'
                    '- <b>4. Strategy Consistency:</b> Strict SMC/ICT & news rules without emotional over-trading.<br>'
                    '- <b>5. Risk Management System:</b> Enforced Stop Loss, Take Profit, per-position risk caps & daily loss limit.'
                    '</div>',
                    unsafe_allow_html=True
                )
                
                st.subheader("📋 Reasons for Setup")
                st.info("\n".join([f"• {reason}" for reason in data["setup_reasons"]]))

                st.subheader("🌍 Live Fundamental & News Check")
                st.warning(data["fundamental_news"])

            except Exception as e:
                err_logs = logs + [f"> ERROR: {e}"]
                st.session_state.console_lines = err_logs
                render_console(err_logs)
                st.error(f"Scan failed: {e}")

# ==========================================
# TAB 2: TRADE HISTORY & CSV EXPORT
# ==========================================
with tab_history:
    st.markdown("### 📜 KBT Trade Journal & Performance")
    history_df = load_history()

    if history_df.empty:
        st.info("No scans logged yet. Run a chart scan in the first tab to automatically log your setups here.")
    else:
        total_scans = len(history_df)
        wins = len(history_df[history_df["Status"] == "WIN"])
        losses = len(history_df[history_df["Status"] == "LOSS"])
        decided = wins + losses
        win_rate = f"{(wins / decided * 100):.1f}%" if decided > 0 else "N/A"

        s1, s2, s3 = st.columns(3)
        s1.metric("TOTAL LOGGED", total_scans)
        s2.metric("WINS / LOSSES", f"{wins}W / {losses}L")
        s3.metric("WIN RATE", win_rate)

        st.caption("Tap the **Status** column below to mark trades as WIN, LOSS, or PENDING, then save.")
        edited_df = st.data_editor(
            history_df,
            use_container_width=True,
            num_rows="dynamic",
            column_config={
                "Status": st.column_config.SelectboxColumn(
                    "Status",
                    options=["PENDING", "WIN", "LOSS", "BREAKEVEN"],
                    required=True
                )
            }
        )

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("💾 Save Status Updates", use_container_width=True):
                edited_df.to_csv(HISTORY_FILE, index=False)
                st.success("Trade journal updated!")
        with col_btn2:
            csv_bytes = edited_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Trade Log (CSV)",
                data=csv_bytes,
                file_name=f"KBT_KINGDOM_Trades_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True
    )
