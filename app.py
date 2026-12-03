import streamlit as st
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import yfinance as yf
import plotly.graph_objects as go
import math
import re
from streamlit_autorefresh import st_autorefresh

# ==========================================
# 1. PAGE CONFIG, BRAND TOKENS, GLOBAL STYLE
# ==========================================
st.set_page_config(page_title="Next Step Trading", layout="wide")

GREEN, RED, BLUE, AMBER, PURPLE = "#26a69a", "#ef5350", "#2962ff", "#f0b90b", "#ab47bc"
BG, PANEL, PANEL2, LINE, TEXT, MUTED = "#0d1117", "#151b26", "#1a2230", "#232c3d", "#e6edf3", "#8b98a8"

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp { background-color: #0d1117; }
.block-container { padding-top: 1rem; padding-bottom: 1rem; }
h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }
p, div, span { font-family: 'IBM Plex Sans', sans-serif; }
.ns-row { display: flex; flex-wrap: wrap; margin: 0 -4px; }
.ns-tile { flex: 1; min-width: 150px; background: #151b26; padding: 14px 16px; border: 1px solid #232c3d; border-radius: 8px; margin: 4px; }
.ns-label { color: #a8b6c6; font-size: 12.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; }
.ns-value { color: #e6edf3; font-size: 26px; font-weight: 600; margin-top: 5px; font-family: 'IBM Plex Mono', monospace; }
.ns-sub { color: #9fadbd; font-size: 12.5px; margin-top: 3px; font-family: 'IBM Plex Mono', monospace; }
.ns-panel { background: #151b26; border: 1px solid #232c3d; border-radius: 8px; padding: 16px 18px; margin-bottom: 8px; }
.ns-section { font-family: 'Space Grotesk', sans-serif; font-size: 16px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #cbd6e2; margin: 10px 0 10px 2px; }
.ns-radar-scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.ns-radar-inner { min-width: 640px; }
@media (max-width: 640px) {
  .ns-tile { flex: 1 1 100%; min-width: 100%; }
  .ns-value { font-size: 23px; }
  .ns-section { font-size: 15px; }
}
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


import time

def _fetch_with_retry(fn, attempts=3, base_delay=1.5):
    """Yahoo rate-limits aggressively. Retry with backoff, then give up quietly."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            last = e
            if i < attempts - 1:
                time.sleep(base_delay * (2 ** i))
    raise last

def fetch_history(ticker, **kwargs):
    return _fetch_with_retry(lambda: yf.Ticker(ticker).history(**kwargs))

def fetch_many_changes(tickers, start_str, end_str):
    """Percent change (first open -> last close) for many tickers in ONE request."""
    if not tickers:
        return {}
    out = {}
    try:
        data = _fetch_with_retry(lambda: yf.download(
            tickers=" ".join(tickers), start=start_str, end=end_str, interval="1d",
            group_by="ticker", auto_adjust=True, progress=False, threads=False))
    except Exception:
        return {}
    if data is None or len(data) == 0:
        return {}
    for t in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if t not in data.columns.get_level_values(0):
                    continue
                sub = data[t].dropna(how="all")
            else:
                sub = data.dropna(how="all")
            if len(sub) < 1:
                continue
            o, c = float(sub["Open"].iloc[0]), float(sub["Close"].iloc[-1])
            if o:
                out[t] = (c / o - 1.0) * 100.0
        except Exception:
            continue
    return out

def fetch_many_closes(tickers, start_str, end_str):
    """DataFrame of daily closes (rows = dates, cols = tickers) in ONE request."""
    if not tickers:
        return None
    try:
        data = _fetch_with_retry(lambda: yf.download(
            tickers=" ".join(tickers), start=start_str, end=end_str, interval="1d",
            group_by="ticker", auto_adjust=True, progress=False, threads=False))
    except Exception:
        return None
    if data is None or len(data) == 0:
        return None
    cols = {}
    for t in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if t not in data.columns.get_level_values(0):
                    continue
                s = data[t]["Close"]
            else:
                s = data["Close"]
            s = s.dropna()
            if len(s):
                cols[t] = s
        except Exception:
            continue
    if not cols:
        return None
    return pd.DataFrame(cols)

def fetch_many_ohlc(tickers, start_str, adjusted=False):
    """{ticker: DataFrame[Open, High, Low, Close]} of daily bars up to today, in ONE request.

    Raw (unadjusted) prices by default, because stops and targets are set against the prices that
    actually traded. Pass adjusted=True for moving averages and pivots, which want a continuous series.
    """
    if not tickers:
        return {}
    try:
        data = _fetch_with_retry(lambda: yf.download(
            tickers=" ".join(tickers), start=start_str, interval="1d",
            group_by="ticker", auto_adjust=bool(adjusted), progress=False, threads=False))
    except Exception:
        return {}
    if data is None or len(data) == 0:
        return {}
    out = {}
    for t in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if t not in data.columns.get_level_values(0):
                    continue
                df = data[t]
            else:
                df = data
            cols = [c_ for c_ in ("Open", "High", "Low", "Close", "Volume") if c_ in df.columns]
            df = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
            if len(df):
                out[t] = df
        except Exception:
            continue
    return out

def fetch_many_last(tickers):
    """Latest close for many tickers in ONE request."""
    if not tickers:
        return {}
    out = {}
    try:
        data = _fetch_with_retry(lambda: yf.download(
            tickers=" ".join(tickers), period="5d", interval="1d",
            group_by="ticker", auto_adjust=True, progress=False, threads=False))
    except Exception:
        return {}
    if data is None or len(data) == 0:
        return {}
    for t in tickers:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if t not in data.columns.get_level_values(0):
                    continue
                sub = data[t].dropna(how="all")
            else:
                sub = data.dropna(how="all")
            if len(sub):
                out[t] = float(sub["Close"].iloc[-1])
        except Exception:
            continue
    return out

def tile(label, value, sub="", color=TEXT):
    return ("<div class='ns-tile'><div class='ns-label'>" + label + "</div>"
            "<div class='ns-value' style='color:" + color + ";'>" + value + "</div>"
            "<div class='ns-sub'>" + sub + "</div></div>")

# Dates may be entered in more than one format across rows, so parse each value
# individually instead of letting pandas infer one format for the whole column.
_DATE_FORMATS = ("%Y-%m-%d", "%m-%d-%Y", "%m/%d/%Y", "%Y/%m/%d",
                 "%m-%d-%y", "%m/%d/%y", "%d-%b-%Y", "%b %d, %Y", "%d %b %Y")

def parse_date_col(s):
    out = []
    for v in s:
        d = pd.NaT
        txt = "" if pd.isna(v) else str(v).strip()
        if txt:
            for fmt in _DATE_FORMATS:
                try:
                    d = pd.to_datetime(txt, format=fmt)
                    break
                except (ValueError, TypeError):
                    continue
            if pd.isna(d):
                try:
                    d = pd.to_datetime(txt, errors="coerce")
                except Exception:
                    d = pd.NaT
        out.append(d)
    return pd.Series(out, index=s.index)

def clean_str(v):
    """Blank for NaN/None; trimmed text otherwise. NaN is truthy, so `v or ""` is not safe."""
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v).strip()

def find_reclaim(day_bars, edge, is_support):
    """First 15-minute close back through `edge` after price had traded beyond it.

    A look below and fail only becomes tradable once price comes back. The entry is the close of the
    first bar that finishes back above a support (or back below a resistance) after the sweep, never
    the extreme of the sweep itself, which nobody is filled at. Returns {price, ts} or None.
    """
    if day_bars is None or len(day_bars) == 0:
        return None
    swept = False
    for ts, b in day_bars.iterrows():
        lo, hi, cl = float(b["Low"]), float(b["High"]), float(b["Close"])
        if is_support:
            if not swept and lo < edge:
                swept = True
            if swept and cl >= edge:
                return dict(price=cl, ts=ts)
        else:
            if not swept and hi > edge:
                swept = True
            if swept and cl <= edge:
                return dict(price=cl, ts=ts)
    return None

def swing_pivots(series, lr=5, want_high=True):
    """Local extremes: a bar that is the highest (or lowest) of the bars either side of it."""
    w = lr * 2 + 1
    roll = series.rolling(w, center=True).max() if want_high else series.rolling(w, center=True).min()
    return series[(series == roll)].dropna()

def watch_state(df, is_long, ext_max=6.0, win=5):
    """Where a name stands against the swing screener's setup, and the price that would put it there.

    The screener wants an established trend, a close within ext_max% of the 21MA, and a dip through the
    21MA inside the last `win` sessions that price has since closed back from. A name that is not there yet
    has a specific price at which it would be: the 21MA (a pullback for a long, a bounce for a short), or
    the 50MA when the trend itself is missing. Returns None when there is not enough history.
    """
    if df is None:
        return None
    df = df.dropna(subset=["Close", "High", "Low"])
    if len(df) < 60:
        return None
    c = df["Close"]
    e21 = c.ewm(span=21, adjust=False).mean()
    s50 = c.rolling(50).mean()
    px, m21, m50 = float(c.iloc[-1]), float(e21.iloc[-1]), float(s50.iloc[-1])
    if pd.isna(m50):
        return None
    pc_ = c.shift(1)
    atr = float(pd.concat([df["High"] - df["Low"], (df["High"] - pc_).abs(), (df["Low"] - pc_).abs()], axis=1).max(axis=1).tail(14).mean())
    ext = (px / m21 - 1.0) * 100.0
    w = int(win)
    if is_long:
        in_trend = px > m21 > m50 and px > m50
        fired = bool((df["Low"].iloc[-w:] < e21.iloc[-w:]).any())
    else:
        in_trend = px < m21 < m50 and px < m50
        fired = bool((df["High"].iloc[-w:] > e21.iloc[-w:]).any())
    near = abs(ext) <= ext_max

    trigger = None
    if in_trend and near and fired:
        state, label = "now", "At the 21MA now"
    elif in_trend and not near:
        state, label, trigger = "extended", ("Extended" if is_long else "Extended down"), m21
    elif in_trend:
        state, label, trigger = "coiling", ("Above the 21MA" if is_long else "Below the 21MA"), m21
    elif is_long and px > m50 and m21 > m50:
        state, label, trigger = "below", "Under the 21MA", m21
    elif (not is_long) and px < m50 and m21 < m50:
        state, label, trigger = "below", "Over the 21MA", m21
    elif is_long and px > m50 and m21 <= m50:
        # price is already above both averages; what is missing is the 21MA crossing above the 50MA
        state, label = "notstacked", "Averages not stacked"
    elif (not is_long) and px < m50 and m21 >= m50:
        state, label = "notstacked", "Averages not stacked"
    else:
        state, label = "notrend", ("Not in an uptrend" if is_long else "Not in a downtrend")
        trigger = max(m21, m50) if is_long else min(m21, m50)

    entry = px if trigger is None else trigger
    if is_long:
        cand = sorted(round(float(x), 2) for x in swing_pivots(df["High"].tail(160), 5, True).values if x > entry * 1.005)
        t1 = cand[0] if cand else None
        room = ((t1 / entry - 1.0) * 100.0) if t1 else None
    else:
        cand = sorted((round(float(x), 2) for x in swing_pivots(df["Low"].tail(160), 5, False).values if x < entry * 0.995),
                      reverse=True)
        t1 = cand[0] if cand else None
        room = ((1.0 - t1 / entry) * 100.0) if t1 else None
    away = 0.0 if trigger is None else (trigger / px - 1.0) * 100.0
    return dict(px=px, m21=m21, m50=m50, ext=ext, state=state, label=label, trigger=trigger,
                away=away, t1=t1, room=room, fired=fired, atr=atr)

def _median(v):
    v = sorted(v)
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2.0

def rolling_followthrough(ohlc, idx_df, n_pairs=12, top=6, today=None):
    """Does one week's strength (or weakness) carry into the next? Re-run over many weeks at once.

    Weeks run Monday's open to Friday's close, as on the movers board. For each of the last `n_pairs`
    completed weeks, the `top` biggest gainers and losers are ranked, then followed through the NEXT week
    and compared with the index. Nothing is stored: every week is recomputed from the same daily bars.
    Returns None when there is not enough history.
    """
    td = pd.Timestamp(today) if today is not None else pd.Timestamp.now()
    if td.tzinfo is not None:
        td = td.tz_localize(None)
    td = td.normalize()

    def weekly(df):
        d = df[["Open", "Close"]].dropna().copy()
        ix = d.index
        if getattr(ix, "tz", None) is not None:
            ix = ix.tz_localize(None)
        d.index = pd.DatetimeIndex(ix).normalize()
        if len(d) == 0:
            return pd.Series(dtype=float)
        g = d.resample("W-FRI")
        wk = pd.DataFrame({"open": g["Open"].first(), "close": g["Close"].last()}).dropna()
        last_bar = d.index.max()
        keep = [lab for lab in wk.index if lab <= last_bar or lab < td]   # the Friday has printed or passed
        wk = wk.loc[keep]
        return (wk["close"] / wk["open"] - 1.0) * 100.0

    R = pd.DataFrame({t: weekly(df) for t, df in ohlc.items() if df is not None and len(df)})
    I = weekly(idx_df)
    if R.empty or I.empty:
        return None
    weeks = [w for w in R.index if w in I.index][-(int(n_pairs) + 1):]
    rows = []
    for w0, w1 in zip(weeks[:-1], weeks[1:]):
        r0, r1 = R.loc[w0], R.loc[w1]
        ok = r0.notna() & r1.notna()
        r0, r1 = r0[ok], r1[ok]
        if len(r0) < top * 2:
            continue
        ranked = r0.sort_values(ascending=False)
        lead, lag = list(ranked.index[:top]), list(ranked.index[-top:])
        i1 = float(I.loc[w1])
        L, G = r1[lead], r1[lag]
        rows.append(dict(w0=w0, w1=w1, lead_next=float(L.mean()), lag_next=float(G.mean()), idx_next=i1,
                         lead_beat=int((L > i1).sum()), lag_trail=int((G < i1).sum()), top=top,
                         leaders=lead, laggards=lag))
    if not rows:
        return None
    n = len(rows)
    return dict(rows=rows, n=n, top=top, names=n * top,
                ex_lead=sum(r["lead_next"] - r["idx_next"] for r in rows) / n,
                ex_lag=sum(r["lag_next"] - r["idx_next"] for r in rows) / n,
                lead_beat=sum(r["lead_beat"] for r in rows), lag_trail=sum(r["lag_trail"] for r in rows),
                weeks_lead_beat=sum(1 for r in rows if r["lead_next"] > r["idx_next"]),
                weeks_lag_trail=sum(1 for r in rows if r["lag_next"] < r["idx_next"]),
                med_lead=_median([r["lead_next"] - r["idx_next"] for r in rows]),
                med_lag=_median([r["lag_next"] - r["idx_next"] for r in rows]))

def level_name(is_sup, bottom, top, label=""):
    txt = ("S " if is_sup else "R ")
    txt += "{:,.0f}".format(bottom) if abs(top - bottom) < 0.5 else "{:,.0f} – {:,.0f}".format(bottom, top)
    if label:
        txt += " (" + label + ")"
    return txt

# ==========================================
# SHARED SCREENER RULES
# ==========================================
UNIVERSE_SECTORS = {
    # semis
    "NVDA":"Semiconductors","AVGO":"Semiconductors","AMD":"Semiconductors","QCOM":"Semiconductors",
    "TXN":"Semiconductors","AMAT":"Semiconductors","MU":"Semiconductors","LRCX":"Semiconductors",
    "KLAC":"Semiconductors","ADI":"Semiconductors","MRVL":"Semiconductors","NXPI":"Semiconductors",
    "ON":"Semiconductors","MCHP":"Semiconductors","INTC":"Semiconductors","SWKS":"Semiconductors",
    "QRVO":"Semiconductors","TER":"Semiconductors","SMCI":"Semiconductors",
    # software
    "MSFT":"Software","ADBE":"Software","CRM":"Software","ORCL":"Software","NOW":"Software",
    "PANW":"Software","CRWD":"Software","ZS":"Software","DDOG":"Software","NET":"Software",
    "MDB":"Software","TEAM":"Software","WDAY":"Software","INTU":"Software","ADSK":"Software",
    "ANSS":"Software","SNPS":"Software","CDNS":"Software","SNOW":"Software","PLTR":"Software",
    # hardware / IT services
    "AAPL":"Tech Hardware","CSCO":"Tech Hardware","IBM":"Tech Hardware","ACN":"Tech Hardware",
    "INFY":"Tech Hardware","HPQ":"Tech Hardware","DELL":"Tech Hardware","WDC":"Tech Hardware",
    "STX":"Tech Hardware","APH":"Tech Hardware","GLW":"Tech Hardware","KEYS":"Tech Hardware",
    # internet / media
    "GOOGL":"Internet & Media","META":"Internet & Media","NFLX":"Internet & Media","DIS":"Internet & Media",
    "CMCSA":"Internet & Media","CHTR":"Internet & Media","WBD":"Internet & Media","PARA":"Internet & Media",
    "EA":"Internet & Media","TTWO":"Internet & Media","RBLX":"Internet & Media","SPOT":"Internet & Media",
    "UBER":"Internet & Media","LYFT":"Internet & Media","DASH":"Internet & Media","ABNB":"Internet & Media",
    "BKNG":"Internet & Media",
    "T":"Telecom","VZ":"Telecom","TMUS":"Telecom",
    # financials
    "JPM":"Banks","BAC":"Banks","WFC":"Banks","C":"Banks","USB":"Banks","PNC":"Banks","TFC":"Banks",
    "COF":"Banks","DFS":"Banks","SYF":"Banks",
    "GS":"Capital Markets","MS":"Capital Markets","SCHW":"Capital Markets","BLK":"Capital Markets",
    "BX":"Capital Markets","KKR":"Capital Markets","APO":"Capital Markets","TROW":"Capital Markets",
    "BEN":"Capital Markets","AMP":"Capital Markets","ICE":"Capital Markets","CME":"Capital Markets",
    "NDAQ":"Capital Markets","MSCI":"Capital Markets","SPGI":"Capital Markets","MCO":"Capital Markets",
    "V":"Payments","MA":"Payments","AXP":"Payments","PYPL":"Payments","FI":"Payments",
    # healthcare
    "JNJ":"Pharma","LLY":"Pharma","PFE":"Pharma","MRK":"Pharma","ABBV":"Pharma","BMY":"Pharma","ZTS":"Pharma",
    "AMGN":"Biotech","GILD":"Biotech","BIIB":"Biotech","VRTX":"Biotech","REGN":"Biotech","MRNA":"Biotech",
    "TMO":"Medical Devices","DHR":"Medical Devices","ABT":"Medical Devices","SYK":"Medical Devices",
    "BSX":"Medical Devices","MDT":"Medical Devices","EW":"Medical Devices","ISRG":"Medical Devices",
    "BDX":"Medical Devices",
    "UNH":"Healthcare Services","HCA":"Healthcare Services","CI":"Healthcare Services","CVS":"Healthcare Services",
    "ELV":"Healthcare Services","MCK":"Healthcare Services","COR":"Healthcare Services",
    # energy, split so refiners cannot stack
    "VLO":"Refiners","MPC":"Refiners","PSX":"Refiners","DINO":"Refiners",
    "XOM":"Oil & Gas","CVX":"Oil & Gas","COP":"Oil & Gas","EOG":"Oil & Gas","OXY":"Oil & Gas",
    "DVN":"Oil & Gas","FANG":"Oil & Gas","HES":"Oil & Gas","APA":"Oil & Gas","MRO":"Oil & Gas",
    "CTRA":"Oil & Gas","EQT":"Oil & Gas",
    "SLB":"Oil Services","HAL":"Oil Services","BKR":"Oil Services",
    "KMI":"Midstream","WMB":"Midstream","OKE":"Midstream","TRGP":"Midstream","LNG":"Midstream",
    # industrials
    "CAT":"Industrials","DE":"Industrials","HON":"Industrials","MMM":"Industrials","EMR":"Industrials",
    "ETN":"Industrials","PH":"Industrials","ITW":"Industrials","CMI":"Industrials","PCAR":"Industrials",
    "URI":"Industrials","FAST":"Industrials","GWW":"Industrials","ROK":"Industrials","DOV":"Industrials",
    "GE":"Industrials",
    "BA":"Aerospace & Defense","LMT":"Aerospace & Defense","RTX":"Aerospace & Defense",
    "NOC":"Aerospace & Defense","GD":"Aerospace & Defense",
    "UNP":"Transports","CSX":"Transports","NSC":"Transports","UPS":"Transports","FDX":"Transports",
    "DAL":"Transports","UAL":"Transports","LUV":"Transports",
    "WM":"Waste","RSG":"Waste",
    # consumer
    "WMT":"Retail","COST":"Retail","TGT":"Retail","HD":"Retail","LOW":"Retail","DG":"Retail",
    "DLTR":"Retail","KR":"Retail","TJX":"Retail","ROST":"Retail","ORLY":"Retail","AZO":"Retail",
    "NKE":"Retail","LULU":"Retail",
    "PG":"Staples","KO":"Staples","PEP":"Staples","PM":"Staples","MO":"Staples","MDLZ":"Staples",
    "KHC":"Staples","GIS":"Staples","K":"Staples","HSY":"Staples","STZ":"Staples","KDP":"Staples",
    "MNST":"Staples","CL":"Staples","KMB":"Staples","EL":"Staples","CHD":"Staples","CLX":"Staples",
    "SYY":"Staples",
    "MCD":"Restaurants & Travel","SBUX":"Restaurants & Travel","CMG":"Restaurants & Travel",
    "YUM":"Restaurants & Travel","DRI":"Restaurants & Travel","MAR":"Restaurants & Travel",
    "HLT":"Restaurants & Travel","LVS":"Restaurants & Travel","MGM":"Restaurants & Travel",
    "RCL":"Restaurants & Travel","CCL":"Restaurants & Travel","NCLH":"Restaurants & Travel",
    "GM":"Autos & Housing","F":"Autos & Housing","APTV":"Autos & Housing","LEN":"Autos & Housing",
    "DHI":"Autos & Housing","PHM":"Autos & Housing","NVR":"Autos & Housing",
    "AMZN":"Consumer Discretionary","TSLA":"Consumer Discretionary",
    # materials, utilities, real estate
    "LIN":"Materials","APD":"Materials","SHW":"Materials","ECL":"Materials","FCX":"Materials",
    "NEM":"Materials","NUE":"Materials","STLD":"Materials","VMC":"Materials","MLM":"Materials",
    "DOW":"Chemicals","DD":"Chemicals","PPG":"Chemicals","ALB":"Chemicals","CF":"Chemicals","MOS":"Chemicals",
    "NEE":"Utilities","DUK":"Utilities","SO":"Utilities","D":"Utilities","AEP":"Utilities","EXC":"Utilities",
    "SRE":"Utilities","XEL":"Utilities","ED":"Utilities","PEG":"Utilities","WEC":"Utilities","ES":"Utilities",
    "PCG":"Utilities","VST":"Utilities","CEG":"Utilities",
    "AMT":"REITs","PLD":"REITs","CCI":"REITs","EQIX":"REITs","PSA":"REITs","SPG":"REITs","O":"REITs",
    "WELL":"REITs","DLR":"REITs","VICI":"REITs","AVB":"REITs","EQR":"REITs",
}
UNIVERSE = sorted(UNIVERSE_SECTORS.keys())
# The wider universe, live from Dec 3, 2026: liquid mid and small caps, sorted into the screener's sector names.
# Names already in UNIVERSE are skipped, and ones Yahoo no longer lists simply drop out of the download.
EXTRA_SECTOR_NAMES = {
    "Semiconductors": "MPWR ONTO ENTG MKSI LSCC RMBS CRUS SLAB POWI SMTC AMKR ACLS FORM ALGM SITM",
    "Software": "MANH GWRE PCOR DT ESTC CFLT PATH S U APPF BL QLYS TENB VRNS RPD BOX DOCN FRSH ZETA BRZE IOT GTLB MDB OKTA ZS NET HUBS TEAM TWLO DOCU",
    "Tech Hardware": "PSTG NTAP SMCI CIEN LITE COHR CRDO ALAB VRT CLS FN JBL FLEX TTMI SANM",
    "Internet & Media": "PINS SNAP RDDT ROKU ETSY CHWY DUOL SPOT TTD APP CVNA W EXPE TRIP",
    "Capital Markets": "HOOD COIN IBKR LPLA SF EVR PJT HLI MARA RIOT",
    "Payments": "AFRM SOFI TOST FOUR",
    "Banks": "WAL ZION EWBC CFG FHN PNFP WBS SNV CMA KEY",
    "Industrials": "AXON FIX EME PWR MTZ STRL POWL GNRC AAON WSO TTEK ACM BLDR UFPI XYL RBC ITT CW WWD",
    "Aerospace & Defense": "HEI KTOS AVAV RKLB ASTS LUNR ACHR JOBY",
    "Transports": "SAIA ODFL XPO KNX JBHT CHRW ARCB LYFT",
    "Autos & Housing": "TOL KBH MTH TMHC IBP BLD RIVN LCID",
    "Retail": "DECK CROX ONON BIRK ELF FIVE BURL ANF AEO URBN GAP BOOT WSM RH DKS ULTA",
    "Restaurants & Travel": "CAVA WING TXRH SHAK DPZ DRI RCL NCLH CCL VIK H",
    "Staples": "CELH BJ SFM COKE KDP",
    "Biotech": "VKTX MDGL INSM EXEL HALO ALNY NBIX SRPT IONS CRSP BEAM NTLA TGTX AXSM CYTK ARWR",
    "Medical Devices": "PODD TNDM IRTC GMED PEN LIVN NVCR MASI INSP TMDX",
    "Healthcare Services": "HIMS OSCR ALHC CNC MOH EHC ACHC DOCS",
    "Oil & Gas": "AR RRC CTRA CHRD MTDR PR SM CIVI MGY EQT APA OVV",
    "Oil Services": "NOV HP PTEN WFRD CHX TDW RIG VAL",
    "Materials": "CLF AA MP CENX ATI CRS KGC AU HMY RGLD EGO CDE HL",
    "Chemicals": "OLN CE HUN EMN AXTA",
    "Utilities": "OKLO SMR TLN NRG AES OGE CNP",
    "REITs": "COLD REXR STAG CUBE EGP",
    "Telecom": "IRDM LUMN",
    "Refiners": "PBF DK",
    "Midstream": "AM PAGP WES",
    "Waste": "CWST CLH",
    "Consumer Discretionary": "PTON YETI",
}
EXTRA_SECTORS = {t_: s_ for s_, n_ in EXTRA_SECTOR_NAMES.items() for t_ in n_.split() if t_ not in UNIVERSE_SECTORS}

# The rules in force until Nov 11, 2026. The Shadow Book judges setups raised before RULES_V2_FROM by these.
SCREEN_RULES_V1 = dict(min_dv=20.0, max_ext=6.0, pullback_win=5, req_rs=True,
                       min_stop_atr=0.75, min_rr=2.0, max_atr=15.0, pos_cap=15.0)
# The live rules from Nov 11, 2026, chosen with the Rule Changes Compared backtest: T1 within 8 ATRs, the 50 / 100 /
# 200MA count as targets when nearer than a swing high, and the next open must be within 1 ATR of the signal close.
RULES_V2_FROM = pd.Timestamp("2026-11-11")
SCREEN_RULES_V2 = dict(SCREEN_RULES_V1, max_atr=8.0, ma_targets=True, max_open_atr=1.0)
# The live rules from Dec 3, 2026, chosen with the "Setups, sectors and universe" backtest: the same setup rules on
# a wider universe (EXTRA_SECTORS, mid and small caps), taking only setups whose group is strong (beat SPY over the
# last 21 sessions and closed above its own 50MA on the signal day). screen_setup ignores the two new keys; the
# screener page, the Shadow Book replay and the alert job apply them.
RULES_V3_FROM = pd.Timestamp("2026-12-03")
SCREEN_DEFAULTS = dict(SCREEN_RULES_V2, universe="wide", group_filter=True)
# every earlier rule set and the first close it no longer applied to, oldest first
RULE_HISTORY = [(RULES_V2_FROM, SCREEN_RULES_V1), (RULES_V3_FROM, SCREEN_RULES_V2)]

@st.cache_data(ttl=3600, show_spinner="Scanning the universe...")
def get_universe_ohlc(tickers, end_str, days=420):
    start = (pd.Timestamp(end_str) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    out = {}
    tl = list(tickers)
    for i in range(0, len(tl), 120):
        chunk = tl[i:i + 120]
        try:
            data = _fetch_with_retry(lambda c=chunk: yf.download(
                tickers=" ".join(c), start=start, end=end_str, interval="1d",
                group_by="ticker", auto_adjust=True, progress=False, threads=False))
        except Exception:
            continue
        if data is None or len(data) == 0:
            continue
        for t in chunk:
            try:
                df = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                df = df.dropna(subset=["Close"])
                if len(df) > 120:
                    out[t] = df
            except Exception:
                continue
    return out


def pick_targets(cands, atr, gap=1.0, n=3, last=None):
    """Take targets nearest-first, skipping any closer than `gap` ATRs to the last one kept.

    Two pivots a few cents apart are one level, not two. Counting them twice makes the
    scale-out plan sell most of the position at essentially the same price. `last` lets a
    second call carry on from targets already chosen.
    """
    out = []
    for x in cands:
        ref = out[-1] if out else last
        if ref is None or abs(x - ref) >= atr * gap:
            out.append(x)
        if len(out) == n:
            break
    return out


def _ma_levels(c, px, above):
    """The 50, 100 and 200 day averages on the far side of price, as extra target candidates (rule option
    ma_targets): a long recovering under its 100MA or 200MA meets them long before an old swing high."""
    out = []
    for n in (50, 100, 200):
        if len(c) >= n:
            v = float(c.tail(n).mean())
            if (v > px * 1.005) if above else (v < px * 0.995):
                out.append(round(v, 2))
    return out

def _cap_targets(tg, px, atr, max_atr, is_long, l, h):
    """Rule option cap_all_targets: T2 and T3 must be as reachable as T1, within max_atr ATRs of price. Targets
    further out are dropped and the gap is refilled from the 60-day Fibonacci extensions inside the limit. T1 itself
    is left to the existing T1 rule, so this never changes which setups qualify, only where they scale out."""
    if not tg:
        return tg
    far = lambda x: abs(x - px) / atr > max_atr + 1e-9
    keep = [tg[0]] + [x for x in tg[1:] if not far(x)]
    if len(keep) < 3 and not far(keep[0]):
        lo60, hi60 = float(l.tail(60).min()), float(h.tail(60).max())
        rng = max(hi60 - lo60, px * 0.02)
        if is_long:
            fibs = sorted(set(round(lo60 + rng * m, 2) for m in (1.272, 1.618, 2.0)))
            fibs = [x for x in fibs if x > keep[-1] and not far(x)]
        else:
            fibs = sorted(set(round(hi60 - rng * m, 2) for m in (1.272, 1.618, 2.0) if hi60 - rng * m > 0), reverse=True)
            fibs = [x for x in fibs if x < keep[-1] and not far(x)]
        keep = keep + pick_targets(fibs, atr, n=3 - len(keep), last=keep[-1])
    return keep

def _reject(why, reason):
    """Note which rule ruled a name out, when the caller asked, and return None exactly as before."""
    if why is not None:
        why.append(reason)
    return None

def screen_setup(t, df, want_long, P, spx_3m, why=None):
    """The swing screener's rules for one name as of the last bar of `df`.

    `P` holds the rule settings and `spx_3m` the index's three-month return at that date, so the live
    screener and any replay of it run exactly the same code. Returns a setup dict or None.
    """
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    px = float(c.iloc[-1])
    e21 = c.ewm(span=21, adjust=False).mean()
    s50 = c.rolling(50).mean()
    if pd.isna(s50.iloc[-1]):
        return _reject(why, 'History too short')
    # Average true range: one ATR is roughly one session of movement, so the
    # distance to a target in ATRs is an estimate of how long it would take.
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = float(tr.tail(14).mean())
    if not atr or pd.isna(atr) or atr <= 0:
        return _reject(why, 'No range data')
    m21, m50 = float(e21.iloc[-1]), float(s50.iloc[-1])
    ext = (px / m21 - 1.0) * 100.0
    dv = float((c * v).tail(20).mean()) / 1e6
    if dv < P["min_dv"]:
        return _reject(why, 'Volume too thin')
    rs = (px / float(c.iloc[-64]) - 1.0) * 100.0 if len(c) > 64 else None

    if want_long and P.get("setup") == "ema8":
        # The shallow version for leaders that never come back to the 21MA (backtest option): a stacked uptrend
        # (price over the 8 EMA, over the 21, over the 50), a dip under the 8 EMA in the last 3 sessions and a close
        # back above it, within max_ext8 % of the 8 EMA. The stop sits under the last 5 sessions' low.
        e8 = c.ewm(span=8, adjust=False).mean()
        m8 = float(e8.iloc[-1])
        if not (px > m8 > m21 > m50):
            return _reject(why, 'Trend not intact')
        if (px / m8 - 1.0) * 100.0 > P.get("max_ext8", 3.0):
            return _reject(why, 'Too far from the 8 EMA')
        if not bool((df["Low"].iloc[-3:] < e8.iloc[-3:]).any()):
            return _reject(why, 'No recent pullback to the 8 EMA')
        if P["req_rs"] and (rs is None or spx_3m is None or rs <= spx_3m):
            return _reject(why, 'Relative strength vs SPX fails')
        stop = float(l.tail(5).min()) * 0.995
    if want_long:
        if P.get("setup") != "ema8":
            if not (px > m21 > m50 and px > m50):
                return _reject(why, 'Trend not intact')
            if ext > P["max_ext"]:
                return _reject(why, 'Too far from the 21MA')
            if not bool((df["Low"].iloc[-int(P["pullback_win"]):] < e21.iloc[-int(P["pullback_win"]):]).any()):
                return _reject(why, 'No recent pullback to the 21MA')
            if P["req_rs"] and (rs is None or spx_3m is None or rs <= spx_3m):
                return _reject(why, 'Relative strength vs SPX fails')
            stop = float(l.tail(10).min()) * 0.995
        if stop >= px:
            return _reject(why, 'Stop on the wrong side')
        risk = px - stop
        if risk < atr * P["min_stop_atr"]:
            return _reject(why, 'Stop too tight')
        cand = sorted(set(round(float(x), 2) for x in swing_pivots(h.tail(160), 5, True).values if x > px * 1.005)
                      | set(_ma_levels(c, px, True) if P.get("ma_targets") else []))
        tg = pick_targets(cand, atr)
        if len(tg) < 3:
            lo60, hi60 = float(l.tail(60).min()), float(h.tail(60).max())
            rng = max(hi60 - lo60, px * 0.02)
            fibs = sorted(set(round(lo60 + rng * m, 2) for m in (1.272, 1.618, 2.0) if lo60 + rng * m > px * 1.005))
            if tg:
                fibs = [x for x in fibs if x > tg[-1]]      # only past the last real level
            tg = tg + pick_targets(fibs, atr, n=3 - len(tg), last=tg[-1] if tg else None)
        if P.get("cap_all_targets"):
            tg = _cap_targets(tg, px, atr, P["max_atr"], True, l, h)
        if not tg:
            return _reject(why, 'No target beyond price')
        rr = (tg[0] - px) / risk
    else:
        if not (px < m21 < m50 and px < m50):
            return _reject(why, 'Trend not intact')
        if abs(ext) > P["max_ext"]:
            return _reject(why, 'Too far from the 21MA')
        if not bool((df["High"].iloc[-int(P["pullback_win"]):] > e21.iloc[-int(P["pullback_win"]):]).any()):
            return _reject(why, 'No recent pullback to the 21MA')
        if P["req_rs"] and (rs is None or spx_3m is None or rs >= spx_3m):
            return _reject(why, 'Relative strength vs SPX fails')
        stop = float(h.tail(10).max()) * 1.005
        if stop <= px:
            return _reject(why, 'Stop on the wrong side')
        risk = stop - px
        if risk < atr * P["min_stop_atr"]:
            return _reject(why, 'Stop too tight')
        cand = sorted(set(round(float(x), 2) for x in swing_pivots(l.tail(160), 5, False).values if x < px * 0.995)
                      | set(_ma_levels(c, px, False) if P.get("ma_targets") else []), reverse=True)
        tg = pick_targets(cand, atr)
        if len(tg) < 3:
            lo60, hi60 = float(l.tail(60).min()), float(h.tail(60).max())
            rng = max(hi60 - lo60, px * 0.02)
            fibs = sorted(set(round(hi60 - rng * m, 2) for m in (1.272, 1.618, 2.0) if 0 < hi60 - rng * m < px * 0.995),
                          reverse=True)
            if tg:
                fibs = [x for x in fibs if x < tg[-1]]      # only past the last real level
            tg = tg + pick_targets(fibs, atr, n=3 - len(tg), last=tg[-1] if tg else None)
        if P.get("cap_all_targets"):
            tg = _cap_targets(tg, px, atr, P["max_atr"], False, l, h)
        if not tg:
            return _reject(why, 'No target beyond price')
        rr = (px - tg[0]) / risk

    if rr < P["min_rr"]:
        return _reject(why, 'Reward to risk below the minimum')
    # entry-quality options (backtest only until chosen): each only ever removes setups
    if P.get("rising_50"):
        w_ = int(P["pullback_win"])
        s50_then = s50.iloc[-11] if len(s50) > 11 else float("nan")
        if pd.isna(s50_then) or ((float(s50.iloc[-1]) <= float(s50_then)) if want_long else (float(s50.iloc[-1]) >= float(s50_then))):
            return _reject(why, '50MA not rising')
        if (float(l.iloc[-w_:].min()) <= float(s50.iloc[-1])) if want_long else (float(h.iloc[-w_:].max()) >= float(s50.iloc[-1])):
            return _reject(why, 'Pullback broke the 50MA')
    if P.get("strong_close"):
        hi_, lo_ = float(h.iloc[-1]), float(l.iloc[-1])
        pos_ = (px - lo_) / (hi_ - lo_) if hi_ > lo_ else 0.5
        if (pos_ < 0.5) if want_long else (pos_ > 0.5):
            return _reject(why, 'Weak close on the signal day')
    if P.get("rs_margin") and spx_3m is not None and rs is not None:
        if ((rs - spx_3m) < P["rs_margin"]) if want_long else ((spx_3m - rs) < P["rs_margin"]):
            return _reject(why, 'Relative strength not strong enough')
    atr_t1 = abs(tg[0] - px) / atr
    if atr_t1 > P["max_atr"]:
        return _reject(why, 'Target too far away')
    if P.get("t1_max_pct") and abs(tg[0] / px - 1.0) * 100.0 > P["t1_max_pct"]:
        return _reject(why, 'Target too far away')
    # Entries here are the last close, but the order goes in at the next open. This is the range of
    # opens at which the setup still clears the two rules that depend on the entry price, with the
    # stop and T1 left where they are: reward at least P["min_rr"] times the risk, and a stop at least
    # P["min_stop_atr"] ATRs away. Outside it the trade is no longer the one that was screened.
    if want_long:
        open_hi = (tg[0] + P["min_rr"] * stop) / (1.0 + P["min_rr"])
        open_lo = stop + atr * P["min_stop_atr"]
        if P.get("max_open_atr"):                   # a gap of more than this many ATRs is a different trade
            open_hi = min(open_hi, px + atr * P["max_open_atr"])
    else:
        open_lo = (P["min_rr"] * stop + tg[0]) / (1.0 + P["min_rr"])
        open_hi = stop - atr * P["min_stop_atr"]
        if P.get("max_open_atr"):
            open_lo = max(open_lo, px - atr * P["max_open_atr"])
    # Flat sizing: every candidate gets the same share of the book, so the risk on each
    # trade is whatever its stop distance makes it. The Risk column shows that figure.
    return dict(t=t, sec=UNIVERSE_SECTORS.get(t, "Other"), px=px, stop=stop, tg=tg, rr=rr,
                ext=ext, rs=rs, atr=atr, atr_t1=atr_t1, stop_atr=risk / atr,
                open_lo=open_lo, open_hi=open_hi,
                raw=float(P["pos_cap"]), size=float(P["pos_cap"]), capped=False)



# ==========================================
# SCREENER SHADOW BOOK
# ==========================================
SHADOW_START = pd.Timestamp("2026-09-25")   # the first screener run: signals from this close onward are tracked
# Streamlit's cache notices edits to the cached function but not to shadow_replay, which it calls. Raise this number
# whenever shadow_replay starts recording something new, so a deploy shows it at once and not up to an hour later.
SHADOW_CACHE_VERSION = 12
SHADOW_PLAN = (0.50, 0.25)                  # share sold at T1 and at T2; the rest goes at the stop or the last target
# The screener went long-only on this date, after the backtest showed its short setup losing in every year since 2022.
# The live shadow book keeps the shorts raised before it as a record and tracks longs only from it. The backtest still
# measures both sides, so the short rules stay in the code.
SHORTS_OFF = pd.Timestamp("2026-10-27")
# Rule changes the backtest compares (each is added on top of SCREEN_RULES_V1, the rules before Nov 11).
RULE_GROUPS = {"Entry quality": "Live + ", "Setups, sectors and universe": "Wider + ", "Targets, entry range and exits": None}
RULE_VARIANTS = {
    "Rules before Nov 11": {},
    "T1 within 8 ATRs": dict(max_atr=8.0),
    "T1 within 20% of price": dict(t1_max_pct=20.0),
    "Nearer targets (50 / 100 / 200MA)": dict(ma_targets=True),
    "Entry within 1 ATR of the close": dict(max_open_atr=1.0),
    "Combined (live from Nov 11): MA targets, T1 within 8 ATRs, entry within 1 ATR": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0),
    "Combined + every target within 8 ATRs": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, cap_all_targets=True),
    "Combined + after T1, trail: daily close under the 21 EMA": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, trail="ema21"),
    "Combined + after T1, trail: under the 10-day low": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, trail="swing10"),
    "Combined + after T1, trail: 3 ATRs under the high": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, trail="chandelier"),
    # entry quality, each on top of the live rules
    "Live + SPX not bearish (above its 21 EMA)": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, spx_filter="not_bear"),
    "Live + SPX bullish (above its 8 EMA)": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, spx_filter="bull"),
    "Live + SPX pulling back (below its 8 EMA)": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, spx_filter="dip"),
    "Live + pullback held a rising 50MA": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, rising_50=True),
    "Live + strong close on the signal day": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, strong_close=True),
    "Live + relative strength 5+ pts over SPX": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, rs_margin=5.0),
    # new setups, sectors and a wider universe, each on top of the live rules
    "Wider + only setups in a strong group": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, group_filter=True),
    "Wider + 8 EMA pullbacks in strong groups": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, ema8=True),
    "Wider + bigger universe (mid and small caps)": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, universe="wide"),
    "Wider + bigger universe and 8 EMA pullbacks": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, universe="wide", ema8=True),
    "Wider + bigger universe, strong groups only": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0, universe="wide",
                                                         group_filter=True),
    "Wider + bigger universe, strong groups, SPX pulling back": dict(ma_targets=True, max_atr=8.0, max_open_atr=1.0,
                                                                      universe="wide", group_filter=True, spx_filter="dip"),
}
# The labelled backtest: the same replay run further back, ending the day before the live shadow book starts,
# so the two never overlap. Each choice is the first close a setup may fire on.
BACKTEST_STARTS = {
    "Since Jan 2022 (includes the 2022 bear market)": "2022-01-03",
    "Since Jan 2023": "2023-01-03",
    "Since Jan 2025 (includes the spring 2025 selloff)": "2025-01-02",
}

def walk_trade(o, h, l, c, k, is_long, entry, stop, tg, plan=SHADOW_PLAN, trail=None):
    """Manage one trade bar by bar from its entry bar `k`, exactly as the swing rules say.

    The entry fills at the open of bar k, so that whole bar is after the fill. A bar that touches both
    the stop and a target counts as a stop, a level price gapped through fills at the open, the stop
    moves to breakeven once T1 prints, and shares come off at T1 and T2 per `plan` with the remainder
    going at the stop or at the last target. Returns the legs sold and whether the trade is finished.

    `trail` (a backtest option) changes what happens after T1: the last target is no longer an exit, and the
    remainder rides a trailing stop instead, never below breakeven:
      "ema21"      out at the next open after a daily close under the 21 EMA (over it, for a short);
      "swing10"    stop under the lowest low of the last 10 sessions (over the highest high), ratcheting only;
      "chandelier" stop 3 ATRs under the highest high since entry (over the lowest low), ratcheting only.
    """
    n_t = len(tg)
    n_sell = min(n_t, len(plan)) if trail else n_t        # with a trail, the last target is not an exit
    stop_now, hits, sold, legs = stop, 0, 0.0, []
    cs = pd.Series(np.asarray(c, dtype=float))
    ema = cs.ewm(span=21, adjust=False).mean().values if trail == "ema21" else None
    if trail == "swing10":
        lo10 = pd.Series(np.asarray(l, dtype=float)).rolling(10).min().values
        hi10 = pd.Series(np.asarray(h, dtype=float)).rolling(10).max().values
    if trail == "chandelier":
        pc = cs.shift(1).values
        hv_, lv_ = np.asarray(h, dtype=float), np.asarray(l, dtype=float)
        tr = np.nanmax(np.vstack([hv_ - lv_, np.abs(hv_ - pc), np.abs(lv_ - pc)]), axis=0)
        atr14 = pd.Series(tr).rolling(14).mean().values
        ext = None
    exit_next_open = False
    for j in range(k, len(c)):
        oj, hj, lj = float(o[j]), float(h[j]), float(l[j])
        if exit_next_open:                                  # the 21 EMA trail: out at this open
            legs.append((1.0 - sold, oj))
            return dict(done=True, exit_idx=j, legs=legs, hits=hits, sold=1.0, last=float(c[j]),
                        how="Trailed out after T%d" % hits)
        if (lj <= stop_now) if is_long else (hj >= stop_now):
            gapped = j > k and ((oj < stop_now) if is_long else (oj > stop_now))
            legs.append((1.0 - sold, oj if gapped else stop_now))
            moved = trail and hits >= 1 and abs(stop_now - entry) > 1e-9
            return dict(done=True, exit_idx=j, legs=legs, hits=hits, sold=1.0, last=float(c[j]),
                        how=("Stopped out" if hits == 0 else ("Trailed out after T%d" % hits if moved
                                                              else "Breakeven after T%d" % hits)))
        while hits < n_sell and ((hj >= tg[hits]) if is_long else (lj <= tg[hits])):
            lvl = tg[hits]
            gapped = j > k and ((oj > lvl) if is_long else (oj < lvl))
            fill = oj if gapped else lvl
            hits += 1
            if hits == n_t and not trail:
                legs.append((1.0 - sold, fill))
                return dict(done=True, exit_idx=j, legs=legs, hits=hits, sold=1.0, last=float(c[j]),
                            how="All targets hit")
            share = plan[hits - 1] if hits - 1 < len(plan) else 0.0
            legs.append((share, fill))
            sold += share
            if hits == 1:
                stop_now = entry
        # end of the session: move the trailing stop for tomorrow (only once T1 has paid)
        if trail and hits >= 1:
            cj = float(c[j])
            if trail == "ema21":
                if (cj < ema[j]) if is_long else (cj > ema[j]):
                    exit_next_open = True
            elif trail == "swing10" and not np.isnan(lo10[j]):
                lvl = float(lo10[j]) * 0.995 if is_long else float(hi10[j]) * 1.005
                stop_now = max(stop_now, lvl) if is_long else min(stop_now, lvl)
            elif trail == "chandelier" and not np.isnan(atr14[j]):
                ext = (max(ext, hj) if ext is not None else hj) if is_long else (min(ext, lj) if ext is not None else lj)
                lvl = ext - 3.0 * float(atr14[j]) if is_long else ext + 3.0 * float(atr14[j])
                stop_now = max(stop_now, lvl) if is_long else min(stop_now, lvl)
    return dict(done=False, exit_idx=None, legs=legs, hits=hits, sold=sold, last=float(c[-1]),
                how=("Open" if hits == 0 else "Open, T%d hit" % hits))

def trade_result(entry, is_long, legs, last=None, remaining=0.0):
    """One return from every leg sold, with any unsold remainder marked to `last`."""
    ret = (lambda px: (px - entry) / entry * 100.0) if is_long else (lambda px: (entry - px) / entry * 100.0)
    tot = sum(share * ret(px) for share, px in legs)
    if remaining > 0 and last is not None:
        tot += remaining * ret(last)
    return tot

def _signal_prep(df, P, start, min_hist, sidx, s_close, prefilter=True, end=None):
    """Per-name arrays and the cheap daily checks that rule most days out before the full rules run.

    Every condition here is necessary for the shared rules to pass, so skipping the days it rejects can never
    drop a real setup (the tests run both ways and compare). Returns None when there is too little history.
    """
    w, tol = int(P["pullback_win"]), 1e-9
    df = df[~df.index.duplicated(keep="last")]
    ix = pd.DatetimeIndex(df.index)
    if ix.tz is not None:
        ix = ix.tz_localize(None)
    ix = ix.normalize()
    n = len(df)
    if n < min_hist + 2:
        return None
    cs = df["Close"]
    e21s, s50s = cs.ewm(span=21, adjust=False).mean(), cs.rolling(50).mean()
    ev, sv, cv = e21s.values, s50s.values, cs.values.astype(float)
    ov, hv, lv = df["Open"].values.astype(float), df["High"].values.astype(float), df["Low"].values.astype(float)
    ar = np.arange(n)
    live = (ar >= min_hist) & (ix >= start)
    if end is not None:                 # a backtest stops raising signals here; its trades still run to today
        live &= ix <= end
    if prefilter:
        dvs = ((cs * df["Volume"]).rolling(20).mean() / 1e6).values
        ext = (cv / ev - 1.0) * 100.0
        dip = (df["Low"] < e21s).astype(float).rolling(w).max().fillna(0).values > 0
        poke = (df["High"] > e21s).astype(float).rolling(w).max().fillna(0).values > 0
        # relative strength against the SPX of each day's own date
        if P["req_rs"]:
            jj = sidx.searchsorted(ix, side="right") - 1
            okj = jj >= 63
            sp = np.full(n, np.nan)
            sp[okj] = (s_close[jj[okj]] / s_close[jj[okj] - 63] - 1.0) * 100.0
            rsv = np.full(n, np.nan)
            rsv[63:] = (cv[63:] / cv[:-63] - 1.0) * 100.0
            rs_long = np.isfinite(sp) & np.isfinite(rsv) & (rsv > sp - 1e-9)
            rs_short = np.isfinite(sp) & np.isfinite(rsv) & (rsv < sp + 1e-9)
        else:
            rs_long = rs_short = np.ones(n, bool)
        # stop distance: the swing-low / swing-high stop must sit at least min_stop_atr ATRs from the close
        pcv = np.r_[np.nan, cv[:-1]]
        trv = np.nanmax(np.vstack([hv - lv, np.abs(hv - pcv), np.abs(lv - pcv)]), axis=0)
        atrv = pd.Series(trv).rolling(14).mean().values
        lo10 = pd.Series(lv).rolling(10).min().values * 0.995
        hi10 = pd.Series(hv).rolling(10).max().values * 1.005
        with np.errstate(invalid="ignore"):
            st_long = np.isfinite(lo10) & (atrv > 0) & (lo10 < cv) & (cv - lo10 >= atrv * P["min_stop_atr"] - 1e-9 * cv)
            st_short = np.isfinite(hi10) & (atrv > 0) & (hi10 > cv) & (hi10 - cv >= atrv * P["min_stop_atr"] - 1e-9 * cv)
        base = np.isfinite(sv) & (dvs >= P["min_dv"] - 1e-9) & live
        long_ok = (base & (cv > ev * (1 - tol)) & (ev > sv * (1 - tol)) & (cv > sv * (1 - tol))
                   & (ext <= P["max_ext"] + 1e-9) & dip & rs_long & st_long)
        short_ok = (base & (cv < ev * (1 + tol)) & (ev < sv * (1 + tol)) & (cv < sv * (1 + tol))
                    & (np.abs(ext) <= P["max_ext"] + 1e-9) & poke & rs_short & st_short)
        if P.get("ema8"):      # the 8 EMA setup's own necessary conditions (backtest option)
            e8v = cs.ewm(span=8, adjust=False).mean().values
            dip8 = (df["Low"].values < e8v).astype(float)
            dip8 = pd.Series(dip8).rolling(3).max().fillna(0).values > 0
            lo5 = pd.Series(lv).rolling(5).min().values * 0.995
            with np.errstate(invalid="ignore"):
                st8 = np.isfinite(lo5) & (atrv > 0) & (lo5 < cv) & (cv - lo5 >= atrv * P["min_stop_atr"] - 1e-9 * cv)
                long8 = (base & (cv > e8v * (1 - tol)) & (e8v > ev * (1 - tol)) & (ev > sv * (1 - tol))
                         & ((cv / e8v - 1.0) * 100.0 <= P.get("max_ext8", 3.0) + 1e-9) & dip8 & rs_long & st8)
        else:
            long8 = np.zeros(n, bool)
        def t1_ok(i, is_long):
            """Necessary condition only: if a pivot target exists, it must be far enough for the reward-to-risk
            and the ATR distance. With no pivot beyond price the screener falls back to extensions, so pass."""
            win = (hv if is_long else lv)[i - 159: i + 1]
            if len(win) < 160:
                return True
            cen = win[5:155]
            roll = sliding_window_view(win, 11).max(axis=1) if is_long else sliding_window_view(win, 11).min(axis=1)
            if is_long:
                piv = cen[(cen == roll) & (cen > cv[i] * 1.005)]
                if piv.size == 0:
                    return True
                reward, risk = piv.min() - cv[i], cv[i] - lo10[i]
            else:
                piv = cen[(cen == roll) & (cen < cv[i] * 0.995)]
                if piv.size == 0:
                    return True
                reward, risk = cv[i] - piv.max(), hi10[i] - cv[i]
            if P.get("ma_targets"):     # an average can be a nearer target than any pivot: only the 2:1 part still holds
                return reward >= P["min_rr"] * risk - 0.01
            return reward >= P["min_rr"] * risk - 0.01 and reward / atrv[i] <= P["max_atr"] + 0.01 / atrv[i]
    else:
        long_ok = short_ok = live
        long8 = live if P.get("ema8") else np.zeros(n, bool)
        t1_ok = lambda i, is_long: True
    return dict(df=df, ix=ix, n=n, ov=ov, hv=hv, lv=lv, cv=cv, long_ok=long_ok, short_ok=short_ok, t1_ok=t1_ok, long8=long8)

def shadow_replay(data, spx, P, start_date=SHADOW_START, plan=SHADOW_PLAN, min_hist=160, prefilter=True, end_date=None,
                  shorts_before=None, rules_before=None, groups=None, extra_sectors=None):
    """Replay the swing screener over history and manage every setup it would have raised.

    For each close from `start_date`, the shared rules are run on exactly the data that existed then
    (including that day's three-month SPX return). A setup is entered at the NEXT open, but only if
    that open is still inside the setup's valid range; otherwise it is recorded as skipped. A name
    already in a trade is not entered again. Nothing is stored: it is recomputed from price history.

    data: {ticker: settled daily OHLCV}, spx: frame with Open and Close.
    `min_hist` is the pivot lookback the live screener always has, so a replayed day sees what the screener saw.
    `prefilter` runs the shared rules only on days where cheap necessary conditions hold (trend, extension,
    pullback window, volume, relative strength, stop distance, a pivot target far enough away); turning it off runs them everywhere and exists
    to prove it changes nothing.
    `end_date`, when given, is the last close a setup may fire on (the backtest stops the day before the live
    book starts); trades opened by then are still managed through the latest bar.
    `shorts_before`, when given, stops short setups from that close on (the screener is long-only from SHORTS_OFF).
    `rules_before`, a (date, rules) pair or a list of them, judges setups that fired before that date by the older rules, so a rule
    change does not rewrite the record kept before it.
    A skipped setup also records what it would have done if taken at that open anyway (`what_if_r`, measured
    against the risk planned at the signal close), so the entry rule itself can be judged.
    """
    start = pd.Timestamp(start_date).normalize()
    end = None if end_date is None else pd.Timestamp(end_date).normalize()
    no_short = None if shorts_before is None else pd.Timestamp(shorts_before).normalize()
    sx = spx[["Open", "Close"]].dropna()
    sidx = pd.DatetimeIndex(sx.index)
    if sidx.tz is not None:
        sidx = sidx.tz_localize(None)
    sidx = sidx.normalize()
    s_open, s_close = sx["Open"].values.astype(float), sx["Close"].values.astype(float)

    def spx_3m_at(date):
        j = int(sidx.searchsorted(date, side="right")) - 1
        return None if j < 63 else (s_close[j] / s_close[j - 63] - 1.0) * 100.0

    def spx_ret(d0, d1):
        j0 = int(sidx.searchsorted(d0, side="left"))
        j1 = int(sidx.searchsorted(d1, side="right")) - 1
        if j0 >= len(sidx) or j1 < j0:
            return None
        return (s_close[j1] / s_open[j0] - 1.0) * 100.0

    csum = np.cumsum(np.insert(s_close, 0, 0.0))

    def spx_above50_at(date):
        """True or False: did SPX close above its 50-day average on `date`? None without 50 sessions of history."""
        j = int(sidx.searchsorted(date, side="right")) - 1
        return None if j < 49 else bool(s_close[j] > (csum[j + 1] - csum[j - 49]) / 50.0)

    s_e8 = pd.Series(s_close).ewm(span=8, adjust=False).mean().values
    s_e21 = pd.Series(s_close).ewm(span=21, adjust=False).mean().values

    def spx_regime_at(date):
        """Chris's short-term read of SPX at that close: below the 21 EMA is Bearish, below the 8 EMA only is a
        Bearish lean, otherwise Bullish. None without 21 sessions of history."""
        j = int(sidx.searchsorted(date, side="right")) - 1
        if j < 20:
            return None
        if s_close[j] < s_e21[j]:
            return "bear"
        return "lean" if s_close[j] < s_e8[j] else "bull"

    # group strength by date (for the group filter and the 8 EMA setup): a group is strong when it beat SPY over the
    # last 21 sessions and closed above its own 50-day average
    g_strong = {}
    if groups and "SPY" in groups:
        spy_ = groups["SPY"]
        for etf_, gc in groups.items():
            if etf_ == "SPY":
                continue
            al = pd.concat([gc.rename("g"), spy_.rename("s")], axis=1).dropna()
            if len(al) < 60:
                continue
            ok_ = ((al["g"] / al["g"].shift(21)) > (al["s"] / al["s"].shift(21))) & (al["g"] > al["g"].rolling(50).mean())
            g_strong[etf_] = (pd.DatetimeIndex(al.index), ok_.values)

    def group_strong_at(sec, date):
        e_ = SECTOR_GROUP_ETF.get(sec)
        if e_ not in g_strong:
            return False
        gix, gv = g_strong[e_]
        j = int(gix.searchsorted(pd.Timestamp(date), side="right")) - 1
        return bool(j >= 0 and gv[j])

    # earlier rule sets: one (date, rules) pair, or a list of them, oldest first; each applies to closes before its date
    rb_list = [] if rules_before is None else ([rules_before] if isinstance(rules_before, tuple) else list(rules_before))

    def rules_at(date):
        for d_, r_ in rb_list:
            if date < d_:
                return r_
        return P

    w, tol, trades = int(P["pullback_win"]), 1e-9, []
    for t, df in data.items():
        is_extra = t in (extra_sectors or {}) and t not in UNIVERSE_SECTORS
        P_pref = dict(P)
        for _d, _r in rb_list:            # the prefilter has to let through anything any of the rule sets could pass
            P_pref["max_atr"] = max(P_pref.get("max_atr", 0), _r.get("max_atr", 0))
            P_pref["ma_targets"] = bool(P_pref.get("ma_targets") or _r.get("ma_targets"))
        prep = _signal_prep(df, P_pref, start, min_hist, sidx, s_close, prefilter, end)
        if prep is None:
            continue
        sec_t = UNIVERSE_SECTORS.get(t) or (extra_sectors or {}).get(t, "Other")
        df, ix, n, ov, hv, lv, cv = prep["df"], prep["ix"], prep["n"], prep["ov"], prep["hv"], prep["lv"], prep["cv"]
        long_ok, short_ok, t1_ok, long8 = prep["long_ok"], prep["short_ok"], prep["t1_ok"], prep["long8"]
        busy_in = busy_out = None
        for i in np.where(long_ok | short_ok | long8)[0]:
            if busy_in is not None and busy_in <= i and (busy_out is None or busy_out > i):
                continue                                   # still in the last trade on this name
            res, is_long = None, None
            # the rule set for this close; set before the checks so an 8 EMA-only signal never reads another day's
            P_i = rules_at(ix[i])
            if is_extra and P_i.get("universe") != "wide":
                continue                                   # a mid or small cap, on a day the wide universe was not in use
            for want_long, ok in ((True, long_ok), (False, short_ok)):
                if not want_long and no_short is not None and ix[i] >= no_short:
                    continue                               # long-only from SHORTS_OFF
                if ok[i] and t1_ok(i, want_long):
                    spx_f = P_i.get("spx_filter")      # backtest option: only take longs in this SPX regime
                    if spx_f and want_long and spx_regime_at(ix[i]) not in {"not_bear": ("bull", "lean"), "bull": ("bull",),
                                                                             "dip": ("lean", "bear")}[spx_f]:
                        continue
                    if P_i.get("group_filter") and want_long and not group_strong_at(sec_t, ix[i]):
                        continue
                    res = screen_setup(t, df.iloc[: i + 1], want_long, P_i, spx_3m_at(ix[i]))
                    if res is not None:
                        is_long = want_long
                        break
            kind_ = "21MA"
            if res is None and long8[i] and P.get("ema8") and group_strong_at(sec_t, ix[i]):
                # the 8 EMA setup, only for names in a strong group (backtest option)
                res = screen_setup(t, df.iloc[: i + 1], True, dict(P, setup="ema8"), spx_3m_at(ix[i]))
                if res is not None:
                    is_long, kind_ = True, "8EMA"
            if res is None:
                continue
            if res["sec"] == "Other":
                res = dict(res, sec=sec_t)
            rec = dict(t=t, sec=res["sec"], side="Long" if is_long else "Short", signal_date=ix[i].date(),
                       signal_px=res["px"], stop=res["stop"], tg=list(res["tg"]), rr_signal=res["rr"],
                       open_lo=res["open_lo"], open_hi=res["open_hi"], last=float(cv[-1]),
                       spx_up=spx_above50_at(ix[i]), spx_reg=spx_regime_at(ix[i]), kind=kind_,
                       atr=res.get("atr"))
            if i == n - 1:
                trades.append(dict(rec, status="Pending"))
                continue
            k = i + 1
            entry = float(ov[k])
            if not (res["open_lo"] <= entry <= res["open_hi"]):
                # what taking it at that open anyway would have done, in R of the risk planned at the signal
                beyond = (entry <= res["stop"]) if is_long else (entry >= res["stop"])
                wi_r, wi_hits = None, None
                if not beyond:
                    wk_ = walk_trade(ov, hv, lv, cv, k, is_long, entry, res["stop"], res["tg"], plan, trail=P_i.get("trail"))
                    res_pct = trade_result(entry, is_long, wk_["legs"], wk_["last"], 0.0 if wk_["done"] else 1.0 - wk_["sold"])
                    plan_risk = abs(res["px"] - res["stop"]) / res["px"] * 100.0
                    wi_r, wi_hits = (res_pct / plan_risk if plan_risk else None), wk_["hits"]
                gap = "above" if entry > res["open_hi"] else "below"
                trades.append(dict(rec, status="Skipped", entry=entry, entry_date=ix[k].date(), gap=gap,
                                   beyond_stop=beyond, what_if_r=wi_r, what_if_hits=wi_hits))
                continue
            wk = walk_trade(ov, hv, lv, cv, k, is_long, entry, res["stop"], res["tg"], plan, trail=P_i.get("trail"))
            risk_pct = abs(entry - res["stop"]) / entry * 100.0
            result = trade_result(entry, is_long, wk["legs"], wk["last"], 0.0 if wk["done"] else 1.0 - wk["sold"])
            end_idx = wk["exit_idx"] if wk["done"] else n - 1
            tg0 = res["tg"][0]
            rr_entry = ((tg0 - entry) / (entry - res["stop"])) if is_long else ((entry - tg0) / (res["stop"] - entry))
            trades.append(dict(rec, status="Closed" if wk["done"] else "Open", entry=entry, entry_date=ix[k].date(),
                               exit_date=(ix[wk["exit_idx"]].date() if wk["done"] else None), how=wk["how"],
                               hits=wk["hits"], result=result, risk_pct=risk_pct,
                               r_mult=(result / risk_pct if risk_pct else None), rr=rr_entry,
                               spx=spx_ret(ix[k], ix[end_idx])))
            busy_in, busy_out = k, (wk["exit_idx"] if wk["done"] else None)
    trades.sort(key=lambda x: (x["signal_date"], x["t"]))
    return trades

def walk_setup(hv, lv, i, entry, stop, tg, is_long):
    """Where a setup that fired on bar `i` stands now, from the daily highs and lows after it.

    Entry is that day's close. A bar that touches both the stop and a target counts as a stop, and the stop
    moves to breakeven once T1 prints. Returns (outcome text, targets reached, finished): the same answers the
    screener's original row-by-row walk gave, without building a row object for every bar.
    """
    n, stop_now, hits = len(tg), stop, 0
    for j in range(i + 1, len(hv)):
        hi, lo = hv[j], lv[j]
        if (lo <= stop_now) if is_long else (hi >= stop_now):
            return ("Stopped out", 0, True) if hits == 0 else ("T%d, then breakeven" % hits, hits, True)
        while hits < n and ((hi >= tg[hits]) if is_long else (lo <= tg[hits])):
            hits += 1
            if hits == 1:
                stop_now = entry
        if hits == n:
            return "All targets hit", hits, True
    return ("Open", 0, False) if hits == 0 else ("T%d hit, still open" % hits, hits, False)

def _spx_prep(spx):
    """The index's closes and its three-month return as of any date, for relative strength on that date."""
    sx = spx[["Close"]].dropna() if spx is not None and len(spx) else pd.DataFrame({"Close": []})
    sidx = pd.DatetimeIndex(sx.index)
    if sidx.tz is not None:
        sidx = sidx.tz_localize(None)
    sidx = sidx.normalize()
    s_close = sx["Close"].values.astype(float)

    def spx_3m_at(date):
        j = int(sidx.searchsorted(date, side="right")) - 1
        return None if j < 63 else (s_close[j] / s_close[j - 63] - 1.0) * 100.0
    return sidx, s_close, spx_3m_at

def find_signals(data, spx, P, start_date, want_long=None, min_hist=160, prefilter=True):
    """Every setup the shared rules raise on each close from `start_date`, with no trade logic on top.

    Each day is judged on exactly the data that existed then, including that day's own three-month SPX
    return. `want_long` None looks both ways. Returns dicts with the setup's numbers plus `fired` (the close
    it appeared on) and `i` (that bar's position), oldest first.
    """
    start = pd.Timestamp(start_date).normalize()
    sidx, s_close, spx_3m_at = _spx_prep(spx)
    out = []
    for t, df in data.items():
        prep = _signal_prep(df, P, start, min_hist, sidx, s_close, prefilter)
        if prep is None:
            continue
        df_, ix = prep["df"], prep["ix"]
        for i in np.where(prep["long_ok"] | prep["short_ok"])[0]:
            for is_long, ok in ((True, prep["long_ok"]), (False, prep["short_ok"])):
                if want_long is not None and is_long != want_long:
                    continue
                if ok[i] and prep["t1_ok"](i, is_long):
                    res = screen_setup(t, df_.iloc[: i + 1], is_long, P, spx_3m_at(ix[i]))
                    if res is not None:
                        out.append(dict(res, fired=ix[i].date(), i=int(i)))
                        break
    out.sort(key=lambda x: (x["fired"], x["t"]))
    return out

def shadow_summary(trades):
    """Headline numbers over every entered trade.

    `wins`, `win_rate`, `avg_r` and the like use closed trades only, which skew negative while a book is
    young: stops resolve in days, winners take weeks. The `_all` figures count open trades at their last
    close, and `long` / `short` break the same numbers out by side.
    """
    ent = [x for x in trades if x["status"] in ("Open", "Closed")]
    closed = [x for x in ent if x["status"] == "Closed"]
    n_c = len(closed)
    rs = [x["r_mult"] for x in closed if x.get("r_mult") is not None]
    vs = [x["result"] - x["spx"] for x in closed if x.get("spx") is not None]
    all_r = [x["r_mult"] for x in ent if x.get("r_mult") is not None]
    sides = {}
    for side in ("Long", "Short"):
        sub = [x for x in ent if x["side"] == side]
        sr = [x["r_mult"] for x in sub if x.get("r_mult") is not None]
        sides[side.lower()] = dict(n=len(sub), closed=sum(1 for x in sub if x["status"] == "Closed"),
                                   open=sum(1 for x in sub if x["status"] == "Open"),
                                   avg_r=(sum(sr) / len(sr) if sr else None), total_r=sum(sr))
    return dict(signals=len(trades), entered=len(ent), closed=n_c, open=len(ent) - n_c,
                total_r_all=sum(all_r), avg_r_all=(sum(all_r) / len(all_r) if all_r else None),
                open_profit=sum(1 for x in ent if x["status"] == "Open" and x["result"] > 0),
                long=sides["long"], short=sides["short"],
                skipped=sum(1 for x in trades if x["status"] == "Skipped"),
                pending=sum(1 for x in trades if x["status"] == "Pending"),
                wins=sum(1 for x in closed if x["result"] > 0),
                win_rate=(sum(1 for x in closed if x["result"] > 0) / n_c * 100.0 if n_c else None),
                avg_result=(sum(x["result"] for x in closed) / n_c if n_c else None),
                avg_r=(sum(rs) / len(rs) if rs else None),
                reached_t1=sum(1 for x in ent if x["hits"] >= 1),
                avg_vs_spx=(sum(vs) / len(vs) if vs else None))

# Sectors that tend to hold up when the market is falling and lag when it rises. One list, edit it here.
DEFENSIVE_SECTORS = {"Utilities", "Staples", "Healthcare Services", "Pharma", "Medical Devices", "Waste", "Telecom", "REITs"}

def sector_group(sec):
    return "Defensive" if sec in DEFENSIVE_SECTORS else "Cyclical"

def shadow_splits(trades):
    """The entered shadow trades cut two ways: by sector type and by SPX trend on the day the setup fired.

    Both cuts use the same trades as the headline numbers, so each one adds back to the total. They exist to
    show whether a pattern (for example shorts failing in an uptrend) is real or just one corner of the book.
    """
    ent = [x for x in trades if x["status"] in ("Open", "Closed")]

    def stats(sub):
        rs = [x["r_mult"] for x in sub if x.get("r_mult") is not None]
        return dict(n=len(sub), closed=sum(1 for x in sub if x["status"] == "Closed"),
                    stopped=sum(1 for x in sub if x["status"] == "Closed" and x["hits"] == 0),
                    t1=sum(1 for x in sub if x["hits"] >= 1),
                    avg_r=(sum(rs) / len(rs) if rs else None), net_r=sum(rs))
    out = []
    for side in ("Long", "Short"):
        for grp in ("Defensive", "Cyclical"):
            out.append(dict(cut="Sector type", side=side, label=grp.lower(),
                            **stats([x for x in ent if x["side"] == side and sector_group(x["sec"]) == grp])))
    for side in ("Long", "Short"):
        for key, label in ((True, "SPX above its 50-day"), (False, "SPX below its 50-day"), (None, "trend unknown")):
            sub = [x for x in ent if x["side"] == side and x.get("spx_up") is key]
            if sub or key is not None:
                out.append(dict(cut="SPX trend", side=side, label=label, **stats(sub)))
    for side in ("Long", "Short"):
        for key, label in (("bull", "SPX above its 8 EMA (bullish)"), ("lean", "SPX below its 8 EMA only (bearish lean)"),
                           ("bear", "SPX below its 21 EMA (bearish)")):
            out.append(dict(cut="SPX regime", side=side, label=label,
                            **stats([x for x in ent if x["side"] == side and x.get("spx_reg") == key])))
    return out

def shadow_splits_html(splits):
    """The two cuts as one table. A row with fewer than four trades is greyed: too few to read anything into."""
    def r_cell(v):
        return "<td style='text-align:right;color:" + MUTED + ";'>n/a</td>" if v is None else (
            "<td style='text-align:right;font-weight:600;color:" + (GREEN if v >= 0 else RED) + ";'>" + "{:+.2f}R".format(v) + "</td>")
    body, cut = "", None
    for s in splits:
        if s["cut"] != cut:
            cut = s["cut"]
            body += ("<tr><td colspan='6' style='color:" + MUTED + ";font-size:11px;text-transform:uppercase;letter-spacing:1px;"
                     "padding-top:12px;'>" + {"Sector type": "By sector type", "SPX trend": "By SPX trend (50-day) on the day the setup fired",
                       "SPX regime": "By SPX short-term regime (8 / 21 EMA) on the day the setup fired"}[cut] + "</td></tr>")
        few = s["n"] < 4
        txt = MUTED if few else TEXT
        body += ("<tr style='color:" + txt + ";'><td>" + ("Longs" if s["side"] == "Long" else "Shorts") + ", " + s["label"] + "</td>"
                 "<td style='text-align:right;'>" + str(s["n"]) + ("<span style='color:" + MUTED + ";font-size:10px;'> few</span>" if few else "") + "</td>"
                 "<td style='text-align:right;'>" + str(s["stopped"]) + "</td><td style='text-align:right;'>" + str(s["t1"]) + "</td>"
                 + r_cell(s["avg_r"]) + r_cell(s["net_r"] if s["n"] else None) + "</tr>")
    return ("<div style='font-size:11.5px;text-transform:uppercase;letter-spacing:1px;color:" + MUTED + ";margin:16px 0 4px 2px;'>"
            "Where it works</div><table class='ns-tbl'><tr><th style='text-align:left;'>Trades</th><th style='text-align:right;'>Entered</th>"
            "<th style='text-align:right;'>Stopped out</th><th style='text-align:right;'>Reached T1</th>"
            "<th style='text-align:right;'>Avg R</th><th style='text-align:right;'>Net R</th></tr>" + body + "</table>"
            "<p style='color:" + MUTED + ";font-size:11.5px;margin:6px 2px 0 2px;'>The same trades as the tiles above, cut two ways, so each "
            "cut adds back to the total. Defensive means " + ", ".join(sorted(DEFENSIVE_SECTORS)) + "; everything else is cyclical. "
            "Trend is whether SPX closed above its 50-day average on the day the setup fired; regime is where SPX closed against "
            "its 8 and 21 EMAs that day (below the 21 is bearish, below the 8 only is a bearish lean). Greyed rows have fewer than four trades. "
            "Treat this as a question to keep watching, not an answer.</p>")

def book_match(rec, book, window_days=7):
    """Did the real Swing Book open this ticker within a week after the screener raised it?"""
    if book is None or "Date_Opened_dt" not in book.columns:
        return False
    d0 = pd.Timestamp(rec["signal_date"])
    rows = book[book["Ticker"].astype(str).str.strip().str.upper() == rec["t"]]
    for d in rows["Date_Opened_dt"].dropna():
        if d0 <= pd.Timestamp(d).normalize() <= d0 + pd.Timedelta(days=window_days):
            return True
    return False

def levels_age(levels_date, last_bar_date):
    """How many sessions old the published levels are: 0 when they cover the latest session or one still to come."""
    try:
        n = int(np.busday_count(pd.Timestamp(levels_date).date(), pd.Timestamp(last_bar_date).date()))
        return max(n, 0)
    except Exception:
        return 0

def mark_open(entry, side, partial, live):
    """(blended return, part still unrealised) for an open position, both as % of the whole position.

    `partial` is [(pct_of_position, price)] for scale-outs already taken; the rest is marked to `live`.
    """
    ret = (lambda px: (px - entry) / entry * 100.0) if side == "Long" else (lambda px: (entry - px) / entry * 100.0)
    rem = max(0.0, 100.0 - sum(w for w, _ in partial))
    realised = sum(ret(px) * w / 100.0 for w, px in partial)
    unreal = ret(live) * rem / 100.0
    return realised + unreal, unreal

def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return "rgba(%d,%d,%d,%.2f)" % (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)

def add_level_layers(fig, zones, price, y_lo, y_hi):
    """Draw every published level on the chart so it reads at a glance, and return what was decided for each.

    zones: [(is_support, bottom, top, label)]. A level is a line when Bottom and Top are the same price and a band
    when they differ. Colour follows where price is NOW: above price red, below green, price inside amber. A level
    that has changed sides since it was published carries an arrow: a published support now above price shows a
    triangle up, a published resistance now below price a triangle down. The two levels nearest price on each side
    are bold. Every level is labelled at the right edge, next to the price axis, with its distance in points.
    """
    span = max(float(y_hi) - float(y_lo), 1.0)
    have_px = price is not None and price == price
    info = []
    for is_sup, bottom, top, lbl in zones:
        dist = None
        if have_px:
            dist = 0.0 if bottom <= price <= top else ((bottom - price) if bottom > price else (top - price))
        info.append(dict(is_sup=is_sup, bottom=bottom, top=top, label=lbl, mid=(bottom + top) / 2.0, dist=dist,
                         line=(top - bottom) < 0.01))
    above = sorted([d for d in info if d["dist"] is not None and d["dist"] > 0], key=lambda d: d["dist"])
    below = sorted([d for d in info if d["dist"] is not None and d["dist"] < 0], key=lambda d: -d["dist"])
    key_ids = {id(d) for d in above[:2] + below[:2] + [d for d in info if d["dist"] == 0.0]}
    key_ids |= {id(d) for d in info if re.search(r"\d+\s*ma|gap", str(d["label"] or ""), re.I)}   # the levels you trade around
    for d in info:
        if d["dist"] is None:
            d["role"] = "support" if d["is_sup"] else "resistance"
        else:
            d["role"] = "resistance" if d["dist"] > 0 else ("support" if d["dist"] < 0 else "inside")
        d["color"] = {"support": GREEN, "resistance": RED, "inside": AMBER}[d["role"]]
        d["flip"] = ""
        if d["dist"] is not None:
            if d["is_sup"] and d["role"] == "resistance":
                d["flip"] = "\u25b2"
            elif (not d["is_sup"]) and d["role"] == "support":
                d["flip"] = "\u25bc"
        d["key"] = id(d) in key_ids
        d["faint"] = not (y_lo <= d["bottom"] <= y_hi or y_lo <= d["top"] <= y_hi)
        d["opacity"] = 0.95 if d["key"] else (0.32 if d["faint"] else 0.6)
        d["width"] = 2.2 if d["key"] else 1.2

    for d in info:
        col = d["color"]
        if d["line"]:
            fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=d["mid"], y1=d["mid"], layer="below",
                          line=dict(color=col, width=d["width"]), opacity=d["opacity"])
        else:
            fig.add_hrect(y0=d["bottom"], y1=d["top"], line_width=0, fillcolor=col,
                          opacity=(0.22 if d["key"] else 0.12), layer="below")
            for edge in (d["bottom"], d["top"]):
                fig.add_shape(type="line", xref="paper", yref="y", x0=0, x1=1, y0=edge, y1=edge, layer="below",
                              line=dict(color=col, width=d["width"] * 0.7), opacity=d["opacity"])

    x_slots, slot, last_y, sep = [0.945, 0.81, 0.675], 0, None, span * 0.04
    for d in sorted(info, key=lambda d: d["mid"]):
        slot = (slot + 1) % len(x_slots) if (last_y is not None and abs(d["mid"] - last_y) < sep) else 0
        last_y, d["slot"] = d["mid"], slot
        txt = level_name(d["is_sup"], d["bottom"], d["top"], d["label"]) + ((" " + d["flip"]) if d["flip"] else "")
        if d["dist"] is not None:
            tail = "inside" if d["dist"] == 0 else ("at price" if abs(d["dist"]) < 0.5 else "{:+.0f}".format(d["dist"]))
            txt += " <span style='color:#c4cfdb'>" + tail + "</span>"
        d["text"] = ("<b>" + txt + "</b>") if d["key"] else txt
        fig.add_annotation(xref="paper", yref="y", x=x_slots[slot], y=d["mid"], xanchor="right",
                           yanchor=("bottom" if d["line"] else "middle"), yshift=(2 if d["line"] else 0), text=d["text"],
                           showarrow=False, font=dict(color="white", size=(13 if d["key"] else 12)),
                           bgcolor=(_rgba(d["color"], 0.85) if d["key"] else "rgba(13,17,23,0.82)"),
                           bordercolor=_rgba(d["color"], 0.85), borderwidth=1, borderpad=3)
    return info

# ==========================================
# IMPLIED RANGE AND LIVE PLAN (Live Cockpit)
# ==========================================
def _daily_by_date(df):
    """Daily closes keyed by plain date (Yahoo's daily index can carry a time zone)."""
    if df is None or not len(df):
        return pd.Series(dtype=float)
    c = df["Close"].dropna()
    ix = pd.DatetimeIndex(c.index)
    if ix.tz is not None:
        ix = ix.tz_localize(None)
    return pd.Series(c.values.astype(float), index=ix.normalize())

# Sector and industry groups for the rotation panel, plus size groups (small and mid caps, equal weight)
ROTATION_GROUPS = [
    ("Sector", "XLK", "Technology"), ("Sector", "XLF", "Financials"), ("Sector", "XLE", "Energy"),
    ("Sector", "XLV", "Health Care"), ("Sector", "XLY", "Consumer Discretionary"), ("Sector", "XLP", "Consumer Staples"),
    ("Sector", "XLI", "Industrials"), ("Sector", "XLB", "Materials"), ("Sector", "XLRE", "Real Estate"),
    ("Sector", "XLU", "Utilities"), ("Sector", "XLC", "Communication Services"),
    ("Industry", "SMH", "Semiconductors"), ("Industry", "IGV", "Software"), ("Industry", "CIBR", "Cybersecurity"),
    ("Industry", "XBI", "Biotech"), ("Industry", "XPH", "Pharma"), ("Industry", "IHI", "Medical Devices"),
    ("Industry", "KBE", "Banks"), ("Industry", "KRE", "Regional Banks"), ("Industry", "ITB", "Homebuilders"),
    ("Industry", "XRT", "Retail"), ("Industry", "XOP", "Oil & Gas Producers"), ("Industry", "OIH", "Oil Services"),
    ("Industry", "ITA", "Aerospace & Defense"), ("Industry", "IYT", "Transports"), ("Industry", "JETS", "Airlines"),
    ("Industry", "GDX", "Gold Miners"), ("Industry", "XME", "Metals & Mining"), ("Industry", "TAN", "Solar"),
    ("Size", "IWM", "Small Caps (Russell 2000)"), ("Size", "MDY", "Mid Caps (S&P 400)"), ("Size", "RSP", "Equal-Weight S&P 500"),
]
# The group each screener sector belongs to, for the "leading group" tag on a setup
SECTOR_GROUP_ETF = {
    "Software": "IGV", "Semiconductors": "SMH", "Staples": "XLP", "Internet & Media": "XLC", "Capital Markets": "XLF",
    "Industrials": "XLI", "Utilities": "XLU", "Retail": "XRT", "Tech Hardware": "XLK", "Oil & Gas": "XOP",
    "Restaurants & Travel": "XLY", "REITs": "XLRE", "Banks": "KBE", "Materials": "XLB", "Medical Devices": "IHI",
    "Transports": "IYT", "Pharma": "XPH", "Healthcare Services": "XLV", "Autos & Housing": "ITB", "Biotech": "XBI",
    "Chemicals": "XLB", "Payments": "XLF", "Midstream": "XLE", "Aerospace & Defense": "ITA", "Refiners": "XLE",
    "Telecom": "XLC", "Oil Services": "OIH", "Waste": "XLI", "Consumer Discretionary": "XLY",
}

def rotation_table(closes, bench="SPY", asof=None):
    """Each group's strength against the S&P 500 (SPY): its 1-month (21 sessions) and 3-month (63 sessions) return
    minus SPY's, and where that puts it:
      Leading      ahead over both;          Weakening  ahead over 3 months, behind over the last month;
      Rotating in  behind over 3 months, ahead over the last month (money moving in);  Lagging  behind over both.
    closes: {ticker: Series of daily closes}. Returns a list of dicts, strongest month first."""
    b = closes.get(bench)
    if b is None:
        return []
    if asof is not None:
        b = b[b.index <= pd.Timestamp(asof)]
    if len(b) < 64:
        return []
    def ret(c_, n_):
        return (float(c_.iloc[-1]) / float(c_.iloc[-1 - n_]) - 1.0) * 100.0
    b1, b3 = ret(b, 21), ret(b, 63)
    out = []
    for grp, etf, name in ROTATION_GROUPS:
        c = closes.get(etf)
        if c is None:
            continue
        if asof is not None:
            c = c[c.index <= pd.Timestamp(asof)]
        if len(c) < 64:
            continue
        r1, r3 = ret(c, 21) - b1, ret(c, 63) - b3
        status = ("Leading" if r1 > 0 else "Weakening") if r3 > 0 else ("Rotating in" if r1 > 0 else "Lagging")
        s50 = float(c.tail(50).mean())
        out.append(dict(group=grp, etf=etf, name=name, r1=r1, r3=r3, status=status, above50=float(c.iloc[-1]) > s50))
    return sorted(out, key=lambda x: -x["r1"])

STATUS_COL = {"Leading": GREEN, "Rotating in": BLUE, "Weakening": AMBER, "Lagging": RED}

def spx_tag_at(spx_closes, date):
    """The tag the backtest found matters for the swing screener: was SPX pulling back (closed under its 8 EMA) or
    strong (at or over it) at that close? spx_closes: SPX closes by plain date. None without enough history."""
    c = spx_closes[spx_closes.index <= pd.Timestamp(date)]
    if len(c) < 30:
        return None
    return "dip" if float(c.iloc[-1]) < float(c.ewm(span=8, adjust=False).mean().iloc[-1]) else "strong"

def spx_chip(tag):
    if tag is None:
        return ""
    col, txt = (GREEN, "SPX PULLING BACK") if tag == "dip" else (MUTED, "SPX STRONG")
    return ("<span title='SPX against its 8 EMA at the signal close. In the backtest, setups taken while SPX was pulling "
            "back averaged about +0.28R; those taken while it was strong, about +0.10R.' style='border:1px solid " + col
            + "; color:" + col + "; font-size:9.5px; font-weight:600; padding:1px 6px; border-radius:4px; margin-left:8px;'>"
            + txt + "</span>")

def implied_ranges(px_daily, vol_daily):
    """The implied range for each session, fixed before it opens: the previous session's close +/- one day of the
    previous session's volatility index (index / 100 / sqrt(252)). Returns a frame by session date with anchor, move,
    lo, hi and that session's actual high, low and close."""
    if px_daily is None or not len(px_daily):
        return pd.DataFrame()
    d = px_daily[["High", "Low", "Close"]].dropna().copy()
    ix = pd.DatetimeIndex(d.index)
    d.index = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
    d = d[~d.index.duplicated(keep="last")]
    v = _daily_by_date(vol_daily)
    v = v[~v.index.duplicated(keep="last")]
    out = []
    for i in range(1, len(d)):
        prev, day = d.index[i - 1], d.index[i]
        vv = v[v.index <= prev]
        if not len(vv):
            continue
        anchor, vol = float(d["Close"].iloc[i - 1]), float(vv.iloc[-1])
        mv = anchor * vol / 100.0 / math.sqrt(252)
        out.append(dict(date=day, anchor=anchor, vol=vol, move=mv, lo=anchor - mv, hi=anchor + mv,
                        high=float(d["High"].iloc[i]), low=float(d["Low"].iloc[i]), close=float(d["Close"].iloc[i])))
    return pd.DataFrame(out).set_index("date") if out else pd.DataFrame()

def range_for_session(px_daily, vol_daily, session_date):
    """Today's fixed range. If the session's own daily bar exists, it is anchored on the bar before it; before the
    session has printed (SPX pre-market), on the last close."""
    d = _daily_by_date(px_daily)
    v = _daily_by_date(vol_daily)
    if not len(d) or not len(v):
        return None
    sd = pd.Timestamp(session_date)
    prior = d[d.index < sd]
    if not len(prior):
        return None
    pv = v[v.index <= prior.index[-1]]
    if not len(pv):
        return None
    anchor, vol = float(prior.iloc[-1]), float(pv.iloc[-1])
    mv = anchor * vol / 100.0 / math.sqrt(252)
    return dict(anchor=anchor, anchor_date=prior.index[-1], vol=vol, move=mv, lo=anchor - mv, hi=anchor + mv)

def range_record(r, last_n=60):
    """How the fixed range held up over the last `last_n` completed sessions."""
    r = r.tail(last_n)
    n = len(r)
    if not n:
        return None
    up, dn = r["high"] > r["hi"], r["low"] < r["lo"]
    inside = r["close"].between(r["lo"], r["hi"])
    return dict(n=n, held=int((~up & ~dn).sum()), closed_in=int(inside.sum()), up=int(up.sum()), dn=int(dn.sum()),
                up_back=int((up & inside).sum()), dn_back=int((dn & inside).sum()), both=int((up & dn).sum()))

def plan_status(plan, bars, now_px):
    """Where each of today's plan setups stands, from today's bars (5-minute, oldest first).

    plan: rows with kind (LBAF, LAAF, Hold, Press), side (Long or Short), level and targets.
    Look below / above and fail: a sweep through the level, then the first close back through it is the entry.
    Hold / Press: price at or beyond the far side of the level (the open counts), then the first close through it.
    A Hold is not taken once the same-side look below / above and fail has fired earlier, as on the Weekly Recap.
    Returns one dict per setup: state (fired, waiting, armed, swept, open_past, blocked), entry, ts, pts, t1, t1_hit, note.
    """
    out = []
    has = bars is not None and len(bars) > 0
    for p in plan:
        kind, X = p["kind"], float(p["level"])
        is_long = p["side"] == "Long"
        tg = p.get("targets") or []
        t1 = tg[0] if tg else None
        r = dict(p, is_long=is_long, t1=t1, state="waiting", entry=None, ts=None, pts=None, t1_hit=None, note="")
        if not has:
            r["note"] = "no prices yet today"
            out.append(r)
            continue
        o = float(bars["Open"].iloc[0])
        ent = None
        if kind in ("LBAF", "LAAF"):
            sup = kind == "LBAF"
            if (sup and o < X) or ((not sup) and o > X):
                r["state"], r["note"] = "open_past", ("opened below it: resistance today" if sup else "opened above it: support today")
                out.append(r)
                continue
            rc = find_reclaim(bars, X, sup)
            if rc is not None:
                ent = (rc["ts"], float(rc["price"]))
            else:
                swept = (float(bars["Low"].min()) < X) if sup else (float(bars["High"].max()) > X)
                if swept:
                    ext = float(bars["Low"].min()) if sup else float(bars["High"].max())
                    r["state"], r["note"] = "swept", "swept to %.0f, waiting for a close back %s %.0f" % (ext, "above" if sup else "below", X)
                else:
                    r["state"], r["note"] = "armed", "%.0f pts away" % abs(now_px - X)
        else:
            armed = False
            for ts, b in bars.iterrows():
                if not armed and ((float(b["Low"]) <= X) if is_long else (float(b["High"]) >= X)):
                    armed = True
                if armed and ((float(b["Close"]) > X) if is_long else (float(b["Close"]) < X)):
                    ent = (ts, float(b["Close"]))
                    break
            if ent is None:
                r["note"] = ("needs a 5-minute close %s %.0f, %.0f pts away" % ("above" if is_long else "below", X, abs(now_px - X))
                             if armed else "price has not been back to it since the open")
        if ent is not None:
            r["state"], r["ts"], r["entry"] = "fired", ent[0], ent[1]
            r["pts"] = (now_px - ent[1]) if is_long else (ent[1] - now_px)
            after = bars[bars.index > ent[0]]
            if t1 is not None:
                r["t1_hit"] = bool(len(after)) and bool((after["High"] >= t1).any() if is_long else (after["Low"] <= t1).any())
        out.append(r)
    # the hold rule: a look below / above and fail that fired first rules out the same-side hold
    for r in out:
        if r["kind"] == "Hold" and r["state"] == "fired":
            rev = "LBAF" if r["is_long"] else "LAAF"
            if any(q["kind"] == rev and q["state"] == "fired" and q["ts"] < r["ts"] for q in out):
                r["state"], r["note"] = "blocked", "not taken: the look %s and fail fired first" % ("below" if r["is_long"] else "above")
                r["entry"] = r["pts"] = r["t1_hit"] = None
    return out

def reader_switch(is_operator):
    """With the right passcode, a sidebar switch to see the page exactly as readers do, without clearing the passcode."""
    if not is_operator:
        return False
    return not st.sidebar.toggle("View as a reader", key="as_reader",
                                 help="Hides everything operator-only so you see what readers see. Switch off to come back.")

# ==========================================
# 2. SIDEBAR NAVIGATION ROUTER
# ==========================================
st.sidebar.title("🧭 Navigation")
page_selection = st.sidebar.radio("Select View:", ["Live Cockpit", "Swing Book", "Weekly Recap", "Swing Screener"])
st.sidebar.divider()

# Database Connections (PASTE LINKS HERE)
SHEET_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vRo0guFofgbGZITI4EGe4aRciVLhlL0zFDmhLLPtxOn1dQ9ErjB3b9PPThlOd7adYmkGv90pv6YiBap/pub?gid=0&single=true&output=csv"
MQ_ES_SHEET_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vRo0guFofgbGZITI4EGe4aRciVLhlL0zFDmhLLPtxOn1dQ9ErjB3b9PPThlOd7adYmkGv90pv6YiBap/pub?gid=1464368299&single=true&output=csv"
MQ_SPX_SHEET_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vRo0guFofgbGZITI4EGe4aRciVLhlL0zFDmhLLPtxOn1dQ9ErjB3b9PPThlOd7adYmkGv90pv6YiBap/pub?gid=818488226&single=true&output=csv"
# The Setups tab: Hold and Press setups (and the planned look below / above and fails) read from each day's plan text
# by the Levels > Import pasted levels script. Same published document as the levels, tab gid 520001.
SETUPS_SHEET_URL = SHEET_URL.replace("gid=0&", "gid=520001&")
SWING_SHEET_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vRo0guFofgbGZITI4EGe4aRciVLhlL0zFDmhLLPtxOn1dQ9ErjB3b9PPThlOd7adYmkGv90pv6YiBap/pub?gid=74511324&single=true&output=csv"

# ==========================================
# SCREENER RECORD (shared by the Swing Book and the Swing Screener)
# ==========================================
@st.cache_data(ttl=3600, show_spinner="Replaying the screener since it started...")
def get_shadow_trades(end_str, live, today_iso, code_version):
    data = get_universe_ohlc(tuple(UNIVERSE), end_str)
    more = get_universe_ohlc(tuple(sorted(EXTRA_SECTORS)), end_str)
    data = dict(data or {}, **(more or {}))
    if not data:
        return None
    if live:       # today's bar is unfinished, so work from the last completed session, as the screener does
        data = {t_: (d_.iloc[:-1] if len(d_) and d_.index[-1].date().isoformat() == today_iso else d_)
                for t_, d_ in data.items()}
    sx_ = fetch_history("^SPX", period="2y", interval="1d")
    if sx_ is None or len(sx_) < 70:
        return None
    gd = get_universe_ohlc(tuple(["SPY"] + [g_[1] for g_ in ROTATION_GROUPS]), end_str)
    grp = {t_: _daily_by_date(d_) for t_, d_ in (gd or {}).items()}
    return shadow_replay(data, sx_, SCREEN_DEFAULTS, SHADOW_START, shorts_before=SHORTS_OFF,
                         rules_before=RULE_HISTORY, groups=grp, extra_sectors=EXTRA_SECTORS)


def shadow_clock():
    """(end_str, live, today_iso) for get_shadow_trades: today's unfinished bar is dropped while the session is open."""
    try:
        now_et = pd.Timestamp.now(tz="US/Eastern")
    except Exception:
        now_et = pd.Timestamp.now()
    live = (now_et.weekday() < 5) and (9 <= now_et.hour < 16)
    end_str = (pd.Timestamp.now().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return end_str, live, now_et.normalize().date().isoformat()

def target_cells(x, hit_mark=True):
    """T1 to T3 of a screener trade: a tick on each one hit, and a target past the T1 limit labelled as the runner's."""
    d0 = pd.Timestamp(x["signal_date"])
    lim = next((r_ for d_, r_ in RULE_HISTORY if d0 < d_), SCREEN_DEFAULTS).get("max_atr", SCREEN_DEFAULTS["max_atr"])
    out = []
    for n_, v in enumerate((list(x["tg"]) + [None, None, None])[:3]):
        if not v:
            out.append("<span style='color:" + MUTED + ";'>-</span>")
            continue
        px_ = "{:,.2f}".format(v)
        hit = hit_mark and x.get("hits", 0) > n_
        if hit:
            out.append("<span style='color:" + GREEN + ";font-weight:600;'>&#10003; " + px_ + "</span>")
        elif x.get("atr") and abs(v - x["signal_px"]) / x["atr"] > lim:
            out.append("<span style='color:" + BLUE + ";'>runner</span><div style='font-size:10.5px;color:" + MUTED + ";'>" + px_ + "</div>")
        else:
            out.append(px_)
    return out

# ==========================================
# PAGE 1: LIVE COCKPIT
# ==========================================
if page_selection == "Live Cockpit":

    st_autorefresh(interval=60000, key="data_refresh")   # only the live page needs to poll

    st.sidebar.title("🎛️ Dashboard Controls")
    selected_asset = st.sidebar.radio("Select Active Asset:", ["E-mini Futures (ES_F)", "S&P 500 Index (SPX)"])
    selected_timeframe = st.sidebar.selectbox("Select Candle Interval:", ["1-Minute", "5-Minute", "15-Minute", "1-Hour", "Daily"], index=2)
    ma_type = st.sidebar.radio("Moving Average Type:", ["EMA", "SMA"], horizontal=True)
    show_mas = st.sidebar.multiselect("Moving Averages on Chart:", ["8", "21", "50", "100"], default=["8", "21", "50"])

    if selected_asset == "E-mini Futures (ES_F)":
        active_ticker, asset_label = "ES=F", "ES_F"
    else:
        active_ticker, asset_label = "^SPX", "SPX"

    if "1-Minute" in selected_timeframe: api_interval, api_period = "1m", "5d"
    elif "5-Minute" in selected_timeframe: api_interval, api_period = "5m", "5d"
    elif "15-Minute" in selected_timeframe: api_interval, api_period = "15m", "5d"
    elif "1-Hour" in selected_timeframe: api_interval, api_period = "1h", "10d"
    else: api_interval, api_period = "1d", "3mo"

    st.title("Next Step Trading: Daily Live Cockpit (" + asset_label + ")")
    try:
        _code = st.secrets.get("SCREENER_PASSCODE", None)
    except Exception:
        _code = None
    operator = reader_switch(bool(_code) and (st.sidebar.text_input("Operator passcode", type="password", key="scr_pass") == _code))

    # The session these numbers are for: today on a weekday; ES after 6 PM ET belongs to the next day's session.
    _now_et = pd.Timestamp.now(tz="US/Eastern")
    _sd = _now_et.normalize().tz_localize(None)
    if active_ticker.endswith("=F") and _now_et.hour >= 18:
        _sd = _sd + pd.Timedelta(days=1)
    while _sd.weekday() >= 5:
        _sd = _sd + pd.Timedelta(days=1) if (active_ticker.endswith("=F") and _sd.weekday() == 6 and _now_et.hour >= 18) \
            else _sd - pd.Timedelta(days=1)
    session_date = _sd.date()

    @st.cache_data(ttl=1800)
    def get_range_data(ticker):
        """A year of daily bars for the product, VIX and VIX1D: the inputs of the fixed implied range and its record."""
        return (fetch_history(ticker, period="1y", interval="1d"), fetch_history("^VIX", period="1y", interval="1d"),
                fetch_history("^VIX1D", period="1y", interval="1d"))

    @st.cache_data(ttl=55)
    def get_bars_5m(ticker):
        h = fetch_history(ticker, period="2d", interval="5m")
        try:
            h.index = h.index.tz_convert("US/Eastern")
        except (TypeError, AttributeError):
            pass
        return h

    # ---- Data fetch ----
    @st.cache_data(ttl=50)
    def get_market_data(ticker, period, interval):
        main_asset = fetch_history(ticker, period=period, interval=interval)
        oil = fetch_history("CL=F", period="2d", interval="15m")
        vix = fetch_history("^VIX", period="2d", interval="15m")
        tf_15m = fetch_history(ticker, period="5d", interval="15m")
        tf_1h = fetch_history(ticker, period="1mo", interval="1h")
        tf_1d = fetch_history(ticker, period="6mo", interval="1d")
        return main_asset, oil, vix, tf_15m, tf_1h, tf_1d

    @st.cache_data(ttl=120)
    def get_implied_spx_open():
        """Where SPX would open if you applied ES's move since the cash close.

        SPX levels get published before the cash market opens, so a gap can flip a
        level's role before the bell. ES trades through globex, so its move since
        Friday's 4pm print is the best available estimate of Monday's cash open.
        """
        try:
            spx_d = fetch_history("^SPX", period="5d", interval="1d")
            es_15 = fetch_history("ES=F", period="5d", interval="15m")
            if spx_d is None or spx_d.empty or es_15 is None or es_15.empty:
                return None
            spx_close = float(spx_d["Close"].iloc[-1])
            spx_date = spx_d.index[-1].date()
            try:
                es_15.index = es_15.index.tz_convert("US/Eastern")
            except (TypeError, AttributeError):
                pass
            ref = es_15[[(d.date() == spx_date and d.hour < 16) for d in es_15.index]]
            if ref.empty:
                return None
            es_ref = float(ref["Close"].iloc[-1])
            es_now = float(es_15["Close"].iloc[-1])
            gap = es_now - es_ref
            return dict(close=spx_close, gap=gap, implied=spx_close + gap, asof=spx_date)
        except Exception:
            return None

    @st.cache_data(ttl=50)
    def get_basis_prices():
        out = {}
        for sym in ["ES=F", "^SPX"]:
            try:
                h = fetch_history(sym, period="1d", interval="1m")
                if not h.empty:
                    out[sym] = float(h["Close"].iloc[-1])
            except Exception:
                pass
        return out

    try:
        df_main, df_oil, df_vix, df_15m, df_1h, df_1d = get_market_data(active_ticker, api_period, api_interval)
    except Exception as e:
        if "RateLimit" in type(e).__name__ or "rate" in str(e).lower():
            st.warning("Yahoo Finance is rate-limiting requests right now. Wait a minute and reload.")
        else:
            st.warning("Market data could not be loaded right now. Wait a moment and reload.")
        st.stop()

    if df_main.empty:
        st.error("⚠️ Data temporarily unavailable.")
        st.stop()

    latest_price = float(df_main['Close'].iloc[-1])
    latest_vix = float(df_vix['Close'].iloc[-1]) if not df_vix.empty else 15.0
    # The implied range is fixed for the session: the prior close +/- one day of the prior close's VIX. It does not
    # move with price, so its high and low can be traded (or sold) as levels and its record measured.
    try:
        rd_px, rd_vix, rd_vix1d = get_range_data(active_ticker)
    except Exception:
        rd_px = rd_vix = rd_vix1d = None
    rng = range_for_session(rd_px, rd_vix, session_date) if rd_px is not None else None
    if rng is not None:
        expected_move_points, em_upper, em_lower = rng["move"], rng["hi"], rng["lo"]
    else:                                   # no daily history right now: fall back to a band around the last price
        expected_move_points = latest_price * (latest_vix / math.sqrt(252)) / 100
        em_upper, em_lower = latest_price + expected_move_points, latest_price - expected_move_points

    # Change vs prior daily close
    chg_pct = None
    try:
        if len(df_1d) >= 2:
            chg_pct = (latest_price / float(df_1d['Close'].iloc[-2]) - 1.0) * 100.0
    except Exception:
        pass

    # ES - SPX basis
    basis = None
    bp = get_basis_prices()
    if "ES=F" in bp and "^SPX" in bp:
        basis = bp["ES=F"] - bp["^SPX"]

    # ---- Vitals row ----
    price_color = TEXT if chg_pct is None else (GREEN if chg_pct >= 0 else RED)
    vit = tile(asset_label + " (Live)", "{:,.2f}".format(latest_price),
               ("" if chg_pct is None else "{:+.2f}% vs prior close".format(chg_pct)), price_color)
    vit += tile("Volatility Index (VIX)", "{:.2f}".format(latest_vix), "drives the implied range")
    if rng is not None:
        vit += tile("Implied Range Today" if session_date == _now_et.date() else "Implied Range, " + _sd.strftime("%a %b %d"),
                    "{:.0f} – {:.0f}".format(em_lower, em_upper),
                    "± {:.0f} pts, fixed from {}'s close {:.0f} (VIX {:.1f})".format(
                        expected_move_points, rng["anchor_date"].strftime("%a"), rng["anchor"], rng["vol"]))
    else:
        vit += tile("Implied Daily Move", "± {:.1f} pts".format(expected_move_points),
                    "{:.0f} – {:.0f} (around the last price)".format(em_lower, em_upper))
    if latest_price > em_upper:
        vit += tile("Room In The Range", "Above the high", "{:.0f} pts over {:.0f}".format(latest_price - em_upper, em_upper), RED)
    elif latest_price < em_lower:
        vit += tile("Room In The Range", "Below the low", "{:.0f} pts under {:.0f}".format(em_lower - latest_price, em_lower), RED)
    else:
        vit += tile("Room In The Range", "▲ {:.0f} · ▼ {:.0f}".format(em_upper - latest_price, latest_price - em_lower),
                    "pts to the implied high / low")
    # regime: the 8 / 21 EMA read off the last settled daily close, and where price is now against those averages
    try:
        _d1 = _daily_by_date(df_1d)
        _d1 = _d1[_d1.index < pd.Timestamp(session_date)]
        if len(_d1) >= 30:
            _c, _e8 = float(_d1.iloc[-1]), float(_d1.ewm(span=8, adjust=False).mean().iloc[-1])
            _e21 = float(_d1.ewm(span=21, adjust=False).mean().iloc[-1])
            def _reg(x_):
                return ("Bearish", RED) if x_ < _e21 else (("Bearish lean", AMBER) if x_ < _e8 else ("Bullish", GREEN))
            _rg, _rc = _reg(_c)
            _lv, _lc = _reg(latest_price)
            vit += tile("Regime (8 / 21 EMA)", _rg, "at {}'s close · now {}{}".format(
                _d1.index[-1].strftime("%a"), _lv.lower(), "" if _lv == _rg else " if it closes here"), _rc)
    except Exception:
        pass
    if operator and basis is not None:
        vit += tile("ES – SPX Basis", "{:+.1f}".format(basis), "operator: add to SPX levels for ES", BLUE)

    imp = get_implied_spx_open()
    if imp is not None and abs(imp["gap"]) >= 0.5:
        gap_col = GREEN if imp["gap"] >= 0 else RED
        vit += tile("Implied SPX Open", "{:,.0f}".format(imp["implied"]),
                    "{:+.0f} vs the {} close ({:,.0f})".format(imp["gap"],
                                                               imp["asof"].strftime("%a"), imp["close"]),
                    gap_col)
    st.markdown("<div class='ns-row'>" + vit + "</div>", unsafe_allow_html=True)

    # ---- How the fixed range has held up (operator only for now) ----
    if operator and rd_px is not None:
        _rec = range_record(implied_ranges(rd_px, rd_vix), 60)
        _rec1 = range_record(implied_ranges(rd_px, rd_vix1d), 60) if rd_vix1d is not None and len(rd_vix1d) else None
        if _rec:
            with st.expander("📏 How the implied range has held up: last %d sessions (operator)" % _rec["n"]):
                def _pc(k_, R_):
                    return "%d of %d (%.0f%%)" % (R_[k_], R_["n"], R_[k_] / R_["n"] * 100.0)
                tl_ = tile("High and low stayed inside", _pc("held", _rec), "a short strangle / iron condor at the range kept its strikes")
                tl_ += tile("Closed inside", _pc("closed_in", _rec), "finished between the implied high and low")
                tl_ += tile("Broke the high", str(_rec["up"]), "%d closed back inside" % _rec["up_back"], AMBER)
                tl_ += tile("Broke the low", str(_rec["dn"]), "%d closed back inside" % _rec["dn_back"], AMBER)
                st.markdown("<div class='ns-row'>" + tl_ + "</div>", unsafe_allow_html=True)
                st.markdown("<p style='color:" + MUTED + ";font-size:12.5px;margin:6px 2px 0 2px;'>Each session's range is the prior close "
                            "± that close's VIX ÷ 100 ÷ √252, set before the session opens and never moved. "
                            + ("With VIX1D (the one-day index) instead: high and low inside %s, closed inside %s. " % (
                                _pc("held", _rec1), _pc("closed_in", _rec1)) if _rec1 else "")
                            + "A break that closes back inside is a fade; one that does not is a trend day.</p>", unsafe_allow_html=True)
    st.divider()

    # ---- Published levels from sheet ----
    levels_note = ""
    levels_asof = None
    try:
        levels_df = pd.read_csv(SHEET_URL)
        filtered_levels = levels_df[levels_df['Ticker'] == active_ticker].copy()
        # With a Date column present, show only the latest published set (not the whole archive)
        if "Date" in filtered_levels.columns and not filtered_levels.empty:
            filtered_levels["_dt"] = parse_date_col(filtered_levels["Date"])
            if filtered_levels["_dt"].notna().any():
                levels_asof = filtered_levels["_dt"].max()
                filtered_levels = filtered_levels[filtered_levels["_dt"] == levels_asof]
    except Exception:
        filtered_levels = pd.DataFrame()
        levels_note = "Levels sheet unavailable: zones and ladder hidden."
    if levels_note:
        st.caption(levels_note)
    elif levels_asof is not None:
        st.caption("Levels as published " + levels_asof.strftime("%b %d, %Y"))
        try:
            n_old = levels_age(levels_asof, df_15m.index[-1])
        except Exception:
            n_old = 0
        if n_old >= 1:
            st.markdown("<div class='ns-panel' style='border-left:3px solid " + AMBER + ";'><span style='font-size:13.5px;"
                        "color:#cdd8e4;'><strong>These levels are " + str(n_old) + " session" + ("" if n_old == 1 else "s")
                        + " old.</strong> The latest published set is for " + levels_asof.strftime("%a %b %d")
                        + "; the current session's levels have not been published yet, so read the zones as context, "
                          "not as today's plan.</span></div>", unsafe_allow_html=True)

    # Cash indices stop printing at 4pm, so while levels are being published overnight the
    # live price is a stale close. Compare the published levels against the implied open
    # instead: a support above that open will act as resistance when the bell rings.
    if (not filtered_levels.empty) and (not active_ticker.endswith("=F")) \
            and imp is not None and abs(imp["gap"]) >= 0.5:
        flipped_levels = []
        for _, _r in filtered_levels.iterrows():
            try:
                _b, _t = float(_r["Bottom"]), float(_r["Top"])
            except Exception:
                continue
            if _b > _t:
                _b, _t = _t, _b
            _mid = (_b + _t) / 2.0
            _sup = str(_r["Type"]).strip().lower() == "support"
            _above = _mid >= imp["implied"]
            if (_sup and _above) or ((not _sup) and not _above):
                _lbl = clean_str(_r.get("Label"))
                _nm = "{:,.0f}".format(_b) if abs(_t - _b) < 0.5 else "{:,.0f} – {:,.0f}".format(_b, _t)
                flipped_levels.append(("Support" if _sup else "Resistance") + " " + _nm
                                      + ((" (" + _lbl + ")") if _lbl else ""))
        if flipped_levels:
            st.markdown("<div class='ns-panel' style='border-left:3px solid " + AMBER + "; margin-top:6px;'>"
                        "<span style='font-size:13.5px; color:#cdd8e4;'><strong>"
                        + str(len(flipped_levels)) + " published level"
                        + ("" if len(flipped_levels) == 1 else "s")
                        + " will change role at the implied open of "
                        + "{:,.0f}".format(imp["implied"]) + ".</strong> "
                        + "; ".join(flipped_levels)
                        + ". A support above the open acts as resistance at the bell, and a resistance "
                          "below it acts as support.</span></div>", unsafe_allow_html=True)

    # ---- Today's plan, live: the published setups and where each one stands ----
    try:
        _ps = pd.read_csv(SETUPS_SHEET_URL)
        _ps = _ps[_ps["Ticker"].astype(str).str.strip() == active_ticker].copy()
        _ps["_dt"] = parse_date_col(_ps["Date"]).dt.normalize()
        _ps = _ps[_ps["_dt"] == pd.Timestamp(session_date)]
    except Exception:
        _ps = pd.DataFrame()
    _plan = []
    for _, _r in _ps.iterrows():
        try:
            _plan.append(dict(kind=str(_r["Kind"]).strip().upper().replace("HOLD", "Hold").replace("PRESS", "Press"),
                              side="Long" if str(_r["Side"]).strip().lower().startswith("l") else "Short",
                              level=float(_r["Level"]),
                              targets=[float(x_) for x_ in re.findall(r"\d+(?:\.\d+)?", str(_r.get("Targets", "")))]
                              if pd.notna(_r.get("Targets")) else []))
        except Exception:
            continue
    # nearest published levels above and below price
    _near = ""
    if not filtered_levels.empty:
        _mids = []
        for _, _r in filtered_levels.iterrows():
            try:
                _b, _t = sorted((float(_r["Bottom"]), float(_r["Top"])))
            except Exception:
                continue
            _mids.append((_b, _t, clean_str(_r.get("Label"))))
        _ab = sorted([m_ for m_ in _mids if m_[0] > latest_price], key=lambda m_: m_[0])
        _be = sorted([m_ for m_ in _mids if m_[1] < latest_price], key=lambda m_: -m_[1])
        _in = [m_ for m_ in _mids if m_[0] <= latest_price <= m_[1]]
        def _nm(m_):
            return ("{:.0f}".format(m_[0]) if abs(m_[1] - m_[0]) < 0.5 else "{:.0f} to {:.0f}".format(m_[0], m_[1])) \
                + (" (" + m_[2] + ")" if m_[2] else "")
        _bits = []
        if _ab:
            _bits.append("▲ <strong>" + _nm(_ab[0]) + "</strong> <span style='color:" + MUTED + ";'>+{:.0f}</span>".format(_ab[0][0] - latest_price))
        if _in:
            _bits.append("inside <strong>" + _nm(_in[0]) + "</strong>")
        if _be:
            _bits.append("▼ <strong>" + _nm(_be[0]) + "</strong> <span style='color:" + MUTED + ";'>-{:.0f}</span>".format(latest_price - _be[0][1]))
        _near = " &nbsp;·&nbsp; ".join(_bits)
    if _plan or _near:
        st.markdown("<div class='ns-section' style='margin-top:14px;'>📋 Today's Plan, Live (" + asset_label + ")</div>",
                    unsafe_allow_html=True)
        if _near:
            st.markdown("<div class='ns-panel' style='font-size:15px;color:" + TEXT + ";'><span style='color:" + MUTED
                        + ";font-size:12px;text-transform:uppercase;letter-spacing:0.8px;'>Nearest levels to "
                        + "{:.0f}".format(latest_price) + "</span>&nbsp;&nbsp; " + _near + "</div>", unsafe_allow_html=True)
    if _plan:
        try:
            _b5 = get_bars_5m(active_ticker)
            _b5 = _b5[_b5.index.date == session_date]
        except Exception:
            _b5 = None
        _st = plan_status(_plan, _b5, latest_price)
        _kind_txt = {"LBAF": "Look below and fail", "LAAF": "Look above and fail"}
        _order = {"fired": 0, "swept": 1, "armed": 2, "waiting": 3, "open_past": 4, "blocked": 5}
        _rows = ""
        for r_ in sorted(_st, key=lambda r_: (not r_["is_long"], _order.get(r_["state"], 9),
                                              r_["ts"].value if r_["ts"] is not None else r_["level"])):
            name_ = _kind_txt.get(r_["kind"]) or (r_["kind"] + (" above" if r_["is_long"] else " below"))
            col_ = GREEN if r_["is_long"] else RED
            if r_["state"] == "fired":
                badge = ("<span style='color:" + GREEN + ";font-weight:700;'>FIRED</span> "
                         + (r_["ts"] + pd.Timedelta(minutes=5)).strftime("%H:%M") + " at {:.0f}".format(r_["entry"]))
                pts_ = ("<span style='font-weight:700;color:" + (GREEN if r_["pts"] >= 0.5 else (RED if r_["pts"] <= -0.5 else TEXT)) + ";'>"
                        + ("{:+.0f}".format(r_["pts"]) if abs(r_["pts"]) >= 0.5 else "0") + "</span>")
            else:
                lab_ = {"swept": ("SWEPT", AMBER), "armed": ("ARMED", BLUE), "waiting": ("WAITING", MUTED),
                        "open_past": ("NOT IN PLAY", MUTED), "blocked": ("NOT TAKEN", MUTED)}[r_["state"]]
                badge = "<span style='color:" + lab_[1] + ";font-weight:700;'>" + lab_[0] + "</span> " + r_["note"]
                pts_ = "<span style='color:" + MUTED + ";'>-</span>"
            t1_ = "-" if r_["t1"] is None else ("{:.0f}".format(r_["t1"]) + (
                " <span style='color:" + GREEN + ";'>hit</span>" if r_["t1_hit"] else ""))
            _rows += ("<tr><td style='color:" + col_ + ";font-weight:600;'>" + name_ + "</td><td>" + "{:.0f}".format(r_["level"])
                      + "</td><td>" + badge + "</td><td style='text-align:right;'>" + pts_ + "</td><td style='text-align:right;'>"
                      + t1_ + "</td></tr>")
        st.markdown("<style>.pl{width:100%;border-collapse:collapse;background:#151b26;border:1px solid #232c3d;font-size:14px;}"
                    ".pl th{font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;color:#a8b6c6;padding:9px 12px;"
                    "border-bottom:1px solid #232c3d;font-weight:600;text-align:left;}.pl td{padding:8px 12px;"
                    "border-bottom:1px solid #1c2434;color:#e6edf3;}</style><table class='pl'><tr><th>Setup</th><th>Level</th>"
                    "<th>Status</th><th style='text-align:right;'>Points now</th><th style='text-align:right;'>T1</th></tr>"
                    + _rows + "</table><p style='color:" + MUTED + ";font-size:12.5px;margin:6px 2px 0 2px;'>From today's "
                    "published plan, on 5-minute bars. Look below / above and fail fires on the first close back through the "
                    "level after a sweep; Hold and Press on the first close through it. A Hold is not taken once the "
                    "same-side look below / above and fail has fired. Points run from the entry to the last price.</p>",
                    unsafe_allow_html=True)
    elif not filtered_levels.empty and levels_asof is not None and levels_asof.date() == session_date:
        st.caption("No trade setups were imported with today's levels, so the live plan is empty.")

    # ---- MenthorQ dealer levels ----
    active_mq_url = MQ_ES_SHEET_URL if active_ticker == "ES=F" else MQ_SPX_SHEET_URL
    mq_dict = {}
    try:
        mq_df = pd.read_csv(active_mq_url, header=None)
        if not mq_df.empty:
            mq_paste = mq_df.to_string(header=False, index=False)
            for line in mq_paste.split('\n'):
                if not line.strip(): continue
                numbers = re.findall(r'[\d,]+\.?\d*', line)
                if numbers:
                    val_str = numbers[-1]
                    val = float(val_str.replace(',', ''))
                    name = line.rsplit(val_str, 1)[0].strip()
                    mq_dict[name] = val
    except Exception:
        pass

    call_res = next((v for k, v in mq_dict.items() if "Call Resistance" in k and "0DTE" not in k), None)
    put_sup = next((v for k, v in mq_dict.items() if "Put Support" in k and "0DTE" not in k), None)
    hvl = next((v for k, v in mq_dict.items() if "HVL" in k or "High Vol Level" in k), None)
    dte_call = next((v for k, v in mq_dict.items() if "0DTE Call" in k), None)
    dte_put = next((v for k, v in mq_dict.items() if "0DTE Put" in k), None)
    range_high = next((v for k, v in mq_dict.items() if "1D Max" in k), None)
    range_low = next((v for k, v in mq_dict.items() if "1D Min" in k), None)

    # ---- Dealer Proximity Radar (HTML, matches Swing Book ladder language) ----
    if operator and call_res and put_sup:       # needs MenthorQ levels entered by hand each day: operator only
        st.markdown("<div class='ns-section'>🎯 Dealer Proximity Radar (" + asset_label + ")</div>", unsafe_allow_html=True)

        marks = [("1D Min", range_low, MUTED), ("0DTE Put", dte_put, GREEN), ("Put Support", put_sup, GREEN),
                 ("HVL", hvl, AMBER), ("Call Res", call_res, RED), ("0DTE Call", dte_call, RED), ("1D Max", range_high, MUTED)]
        marks = [(n, float(v), c) for (n, v, c) in marks if v is not None]
        marks.sort(key=lambda m: m[1])

        all_vals = [v for _, v, _ in marks] + [latest_price]
        lo, hi = min(all_vals) - 15.0, max(all_vals) + 15.0
        span = hi - lo

        def rpct(v):
            return max(0.0, min(100.0, (v - lo) / span * 100.0))

        zones = ""
        zones += "<div style='position:absolute; top:44px; left:0; width:" + "{:.1f}".format(rpct(put_sup)) + "%; height:6px; background:rgba(38,166,154,0.28); border-radius:3px;'></div>"
        zones += "<div style='position:absolute; top:44px; left:" + "{:.1f}".format(rpct(call_res)) + "%; right:0; height:6px; background:rgba(239,83,80,0.28); border-radius:3px;'></div>"

        lp_pct = rpct(latest_price)
        MIN_GAP = 13.0         # % of track width needed between labels sharing a lane
        LIVE_GAP = 12.0        # clearance required around the live price tag (lane 0)
        # lane 0 = above track, lanes 1 and 2 = stacked below it
        lane_top = {0: 0, 1: 50, 2: 78}
        last_x = {0: -999.0, 1: -999.0, 2: -999.0}

        mk = ""
        for name, val, color in marks:
            x_val = rpct(val)
            lane = None
            for cand in (0, 1, 2):
                if x_val - last_x[cand] < MIN_GAP:
                    continue
                if cand == 0 and abs(x_val - lp_pct) < LIVE_GAP:
                    continue
                lane = cand
                break
            if lane is None:
                # nothing clear: take the lane with the most room, never lane 0 near the live tag
                options = [c for c in (0, 1, 2) if not (c == 0 and abs(x_val - lp_pct) < LIVE_GAP)]
                lane = max(options, key=lambda c: x_val - last_x[c])
            last_x[lane] = x_val
            x = "{:.1f}".format(x_val)

            if lane == 0:
                mk += ("<div style='position:absolute; left:" + x + "%; top:0; transform:translateX(-50%); text-align:center; width:96px;'>"
                       "<div style='color:" + color + "; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;'>" + name + "</div>"
                       "<div style='color:" + TEXT + "; font-family:IBM Plex Mono,monospace; font-size:14px; font-weight:600;'>" + "{:,.0f}".format(val) + "</div>"
                       "<div style='width:2px; height:14px; background:" + color + "; margin:2px auto 0;'></div></div>")
            else:
                connector = "" if lane == 1 else "<div style='width:2px; height:28px; background:" + color + "; opacity:0.55; margin:0 auto;'></div>"
                mk += ("<div style='position:absolute; left:" + x + "%; top:" + str(lane_top[lane]) + "px; transform:translateX(-50%); text-align:center; width:96px;'>"
                       + connector +
                       "<div style='width:2px; height:14px; background:" + color + "; margin:0 auto 2px;'></div>"
                       "<div style='color:" + TEXT + "; font-family:IBM Plex Mono,monospace; font-size:14px; font-weight:600;'>" + "{:,.0f}".format(val) + "</div>"
                       "<div style='color:" + color + "; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;'>" + name + "</div></div>")

        lp = "{:.1f}".format(rpct(latest_price))
        mk += ("<div style='position:absolute; left:" + lp + "%; top:26px; transform:translateX(-50%); text-align:center; z-index:3;'>"
               "<div style='background:" + BLUE + "; color:white; font-family:IBM Plex Mono,monospace; font-size:14px; font-weight:600; padding:2px 8px; border-radius:4px; white-space:nowrap;'>" + "{:,.1f}".format(latest_price) + "</div>"
               "<div style='width:2px; height:18px; background:white; margin:1px auto 0;'></div></div>")

        radar = ("<div class='ns-panel' style='padding:14px 40px 10px;'>"
                 "<div class='ns-radar-scroll'><div class='ns-radar-inner' style='position:relative; height:136px;'>"
                 "<div style='position:absolute; top:44px; left:0; right:0; height:6px; background:#222a38; border-radius:3px;'></div>"
                 + zones + mk + "</div></div></div>")
        st.markdown(radar, unsafe_allow_html=True)

    # ---- Main price chart with MAs and published level zones ----
    fig = go.Figure(data=[go.Candlestick(x=df_main.index, open=df_main['Open'], high=df_main['High'], low=df_main['Low'], close=df_main['Close'],
                                         name=asset_label, increasing_line_color=GREEN, increasing_fillcolor=GREEN,
                                         decreasing_line_color=RED, decreasing_fillcolor=RED)])

    ma_colors = {"8": "#e6edf3", "21": BLUE, "50": AMBER, "100": PURPLE}
    for p in show_mas:
        n = int(p)
        if len(df_main) > n:
            if ma_type == "EMA":
                series = df_main['Close'].ewm(span=n, adjust=False).mean()
            else:
                series = df_main['Close'].rolling(window=n).mean()
            fig.add_trace(go.Scatter(x=df_main.index, y=series, mode='lines', name=p + ma_type,
                                     line=dict(color=ma_colors[p], width=1.3)))

    # --- Initial view is zoomed to the price action; ALL zones are drawn so zooming out reveals them ---
    p_hi, p_lo = float(df_main['High'].max()), float(df_main['Low'].min())
    pad = max((p_hi - p_lo) * 0.07, expected_move_points * 0.12)
    y_hi, y_lo = p_hi + pad, p_lo - pad

    all_zones = []
    for _, row in filtered_levels.iterrows():
        try:
            zone_type, bottom, top = row['Type'], float(row['Bottom']), float(row['Top'])
        except Exception:
            continue
        if bottom > top:
            bottom, top = top, bottom
        lbl = clean_str(row.get("Label"))
        all_zones.append((str(zone_type).strip().lower() == "support", bottom, top, lbl))

    try:
        px_now = float(latest_price)
    except Exception:
        px_now = None
    add_level_layers(fig, all_zones, px_now, y_lo, y_hi)
    try:       # open on the data, with a margin on the right for the level labels; panning and zooming work as before
        x_first, x_last = df_main.index[0], df_main.index[-1]
        x_range = [x_first, x_last + (x_last - x_first) * 0.18]
    except Exception:
        x_range = None

    for y_val, tag in [(em_upper, "Implied high"), (em_lower, "Implied low")]:
        fig.add_hline(y=y_val, line_dash="dash", line_color="#00BFFF", line_width=1.2)
        fig.add_annotation(xref="paper", x=0.995, y=y_val, xanchor="right", yanchor="middle", text=tag,
                           showarrow=False, font=dict(color="white", size=12), bgcolor="#00BFFF", borderpad=3)

    fig.update_layout(xaxis_rangeslider_visible=False, template="plotly_dark", height=620,
                      yaxis=dict(side="right", range=[y_lo, y_hi], fixedrange=False, tickfont=dict(size=13)),
                      xaxis=dict(fixedrange=False, tickfont=dict(size=13), range=x_range),
                      dragmode="pan",
                      paper_bgcolor=BG, plot_bgcolor="#10151f",
                      margin=dict(l=10, r=10, t=34, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                                  bgcolor="rgba(0,0,0,0)", font=dict(size=13)))
    st.plotly_chart(fig, theme=None, use_container_width=True,
                    config={"scrollZoom": True, "displaylogo": False,
                            "modeBarButtonsToRemove": ["select2d", "lasso2d"]})
    st.caption("Scroll or drag to zoom out. Every published level is plotted: red above the last price, green below, bold nearest, "
               "a triangle when it has changed sides, numbers in points from price.")

    st.divider()

    # ---- Multi-Timeframe Trend Confluence ----
    st.markdown("<div class='ns-section'>🧲 Trend Confluence Engine (Price vs Moving Averages)</div>", unsafe_allow_html=True)

    def analyze_trend(df):
        if df.empty or len(df) < 50: return "Data Insufficient", MUTED
        d = df.copy()
        d['SMA_20'] = d['Close'].rolling(window=20).mean()
        d['SMA_50'] = d['Close'].rolling(window=50).mean()
        curr, s20, s50 = d['Close'].iloc[-1], d['SMA_20'].iloc[-1], d['SMA_50'].iloc[-1]
        if curr > s20 and s20 > s50: return "Strong Bullish", GREEN
        elif curr < s20 and s20 < s50: return "Strong Bearish", RED
        elif curr > s20: return "Weak Bullish / Choppy", "#5c8d89"
        else: return "Weak Bearish / Choppy", "#b46a68"

    trends = [("15-Minute (Intraday)", *analyze_trend(df_15m)),
              ("1-Hour (Swing)", *analyze_trend(df_1h)),
              ("Daily (Macro)", *analyze_trend(df_1d))]
    tr_html = ""
    for name, label, color in trends:
        tr_html += ("<div class='ns-tile' style='text-align:center; border-bottom:4px solid " + color + ";'>"
                    "<div class='ns-label'>" + name + "</div>"
                    "<div style='color:" + color + "; font-size:17px; font-weight:600; margin-top:6px;'>" + label + "</div></div>")
    st.markdown("<div class='ns-row'>" + tr_html + "</div>", unsafe_allow_html=True)

    st.divider()

    # ---- Macro Risk Engine ----
    st.markdown("<div class='ns-section'>🌐 Macro Risk Engine (Crude Oil & VIX)</div>", unsafe_allow_html=True)
    macro_col1, macro_col2 = st.columns(2)

    def build_candlestick_mini(df, title):
        chg = ""
        try:
            c0, c1 = float(df['Close'].iloc[0]), float(df['Close'].iloc[-1])
            chg = "  ({:+.1f}%)".format((c1 / c0 - 1) * 100.0)
        except Exception:
            pass
        fig_mini = go.Figure(data=[go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
                                                  increasing_line_color=GREEN, increasing_fillcolor=GREEN,
                                                  decreasing_line_color=RED, decreasing_fillcolor=RED)])
        fig_mini.update_layout(title=dict(text=title + chg, font=dict(size=14, color="white")),
                               xaxis_rangeslider_visible=False, template="plotly_dark", height=330,
                               paper_bgcolor=BG, plot_bgcolor="#10151f",
                               margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(side="right"))
        return fig_mini

    with macro_col1: st.plotly_chart(build_candlestick_mini(df_oil, "Crude Oil Futures (CL_F)"), theme=None, use_container_width=True)
    with macro_col2: st.plotly_chart(build_candlestick_mini(df_vix, "Volatility Index (VIX)"), theme=None, use_container_width=True)

    st.markdown("<p style='color:" + MUTED + "; font-size:11px; text-align:center; margin-top:10px;'>"
                "Prices via Yahoo Finance and may be delayed. This is not trading advice. This is purely for information/education.</p>",
                unsafe_allow_html=True)

# ==========================================
# PAGE 2: SWING BOOK
# ==========================================
elif page_selection == "Swing Book":

    st.title("📒 Next Step Trading: Swing Book")
    st.markdown("<p style='color: gray; font-size: 16px;'>Multi-day swing positions &middot; managed alongside the daily SPX / ES_F levels</p>", unsafe_allow_html=True)

    # ---- Book rules (edit these to your parameters) ----
    BOOK_OPENED = "Jul 2026"
    RISK_PER_TRADE = "1–2%"
    MAX_OPEN_POSITIONS = 6

    GREEN, RED, MUTED, PANEL, LINE = "#26a69a", "#ef5350", "#8b98a8", "#151b26", "#233"

    @st.cache_data(ttl=120)
    def load_swing_book(url):
        df = pd.read_csv(url)
        df = df.dropna(subset=["Ticker"])
        df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
        df["Status"] = df["Status"].astype(str).str.strip().str.upper()
        df["Side"] = df["Side"].astype(str).str.strip().str.title()
        return df

    @st.cache_data(ttl=300)
    def get_live_prices(tickers):
        # One batched request for every open position
        return fetch_many_last(list(tickers))

    try:
        book = load_swing_book(SWING_SHEET_URL)
    except Exception:
        st.info("Swing Book data unavailable. Check that SWING_SHEET_URL points to the published CSV of your SwingBook tab.")
        st.stop()

    open_df = book[book["Status"] == "OPEN"].copy()
    closed_df = book[book["Status"] == "CLOSED"].copy()

    # ---- Exit legs: a trade can be scaled out at T1, T2 and a final exit ----
    def _num(v):
        try:
            if v is None or (isinstance(v, str) and not v.strip()):
                return None
            f = float(v)
            return None if pd.isna(f) else f
        except Exception:
            return None

    def partial_legs(row):
        """Scale-outs only: [(pct_of_position, price)] for Exit1 and Exit2."""
        out = []
        for i in (1, 2):
            px = _num(row.get("Exit%d_Price" % i))
            pc = _num(row.get("Exit%d_Pct" % i))
            if px and pc and pc > 0:
                out.append((pc, px))
        return out

    def exit_legs(row):
        """Every filled leg including the final exit, which takes whatever is left."""
        legs = partial_legs(row)
        taken = sum(w for w, _ in legs)
        final = _num(row.get("Exit_Price"))
        if final:
            legs = legs + [(max(0.0, 100.0 - taken), final)]
        return legs, taken

    def leg_return(entry, price, side):
        return ((price - entry) / entry * 100.0) if side == "Long" else ((entry - price) / entry * 100.0)

    def blended_result(row, live=None):
        """Weighted return across filled legs.

        With `live`, the position is still open: realised scale-outs are blended with
        the unsold remainder marked to the current price.
        """
        entry = _num(row.get("Entry"))
        if not entry:
            return None
        side = row.get("Side", "Long")
        if live is not None:
            legs = partial_legs(row)
            rem = max(0.0, 100.0 - sum(w for w, _ in legs))
            if rem > 0:
                legs = legs + [(rem, live)]
        else:
            legs, _ = exit_legs(row)
        legs = [(w, p) for w, p in legs if w > 0]
        if not legs:
            return None
        tot = sum(w for w, _ in legs)
        return sum(leg_return(entry, p, side) * (w / tot) for w, p in legs)

    def _avg_exit_txt(row):
        legs, _ = exit_legs(row)
        if not legs:
            return "-"
        tot = sum(w for w, _ in legs)
        avg = sum(p * w for w, p in legs) / tot if tot else legs[-1][1]
        return "{:,.2f}".format(avg)

    def _legs_txt(row):
        legs, _ = exit_legs(row)
        n = len([1 for w, _ in legs if w > 0])
        return "-" if n <= 1 else str(n)

    # ---- Closed trade results ----
    def closed_result(row):
        return blended_result(row)
    if not closed_df.empty:
        closed_df["Result %"] = closed_df.apply(closed_result, axis=1)
        closed_df = closed_df.dropna(subset=["Result %"])

    # ---- SPX benchmark ----
    @st.cache_data(ttl=900)
    def get_bench_daily(start_str):
        h = fetch_history("^SPX", start=start_str)
        if h.empty:
            return None
        h = h.copy()
        try:
            h.index = h.index.tz_localize(None)
        except (TypeError, AttributeError):
            pass
        return h[["Close"]]

    def bench_px_on(hist, ts):
        """Closing price on the last index session at or before ts."""
        if hist is None or ts is None or pd.isna(ts):
            return None
        sub = hist[hist.index <= ts]
        if sub.empty:
            sub = hist  # trade dated before available history; fall back to first bar
            return float(sub["Close"].iloc[0])
        return float(sub["Close"].iloc[-1])

    for col in ["Date_Opened", "Date_Closed"]:
        if col in book.columns:
            book[col + "_dt"] = parse_date_col(book[col])
    for _df in (open_df, closed_df):
        for col in ["Date_Opened", "Date_Closed"]:
            if col in _df.columns:
                _df[col + "_dt"] = parse_date_col(_df[col])

    inception_dt = book["Date_Opened_dt"].min() if "Date_Opened_dt" in book.columns else None
    bench_hist = None
    if inception_dt is not None and pd.notna(inception_dt):
        try:
            bench_hist = get_bench_daily((inception_dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d"))
        except Exception:
            bench_hist = None

    bench_since_inception = None
    if bench_hist is not None and inception_dt is not None and pd.notna(inception_dt):
        p0, p1 = bench_px_on(bench_hist, inception_dt), float(bench_hist["Close"].iloc[-1])
        if p0:
            bench_since_inception = (p1 / p0 - 1.0) * 100.0

    if not closed_df.empty and bench_hist is not None:
        def bench_over_trade(row):
            p0 = bench_px_on(bench_hist, row.get("Date_Opened_dt"))
            p1 = bench_px_on(bench_hist, row.get("Date_Closed_dt"))
            if not p0 or not p1:
                return None
            return (p1 / p0 - 1.0) * 100.0
        closed_df["SPX %"] = closed_df.apply(bench_over_trade, axis=1)
        closed_df["vs SPX"] = closed_df["Result %"] - closed_df["SPX %"]

    # ---- Scoreboard: rules until trades close, then live stats ----
    def tile(label, value, sub, color="white"):
        return (
            "<div style='flex:1; min-width:150px; background:" + PANEL + "; padding:14px 16px; "
            "border:1px solid " + LINE + "; border-radius:8px; margin:4px;'>"
            "<div style='color:" + MUTED + "; font-size:11px; text-transform:uppercase; letter-spacing:1px;'>" + label + "</div>"
            "<div style='color:" + color + "; font-size:22px; font-weight:bold; margin-top:4px;'>" + value + "</div>"
            "<div style='color:" + MUTED + "; font-size:11px; margin-top:2px;'>" + sub + "</div></div>"
        )

    # Open positions, marked to the last price. Closed-only figures lean negative while winners are still running,
    # so the open book is shown beside them. Realised scale-outs are already in the monthly figures; `unreal` is
    # only the part not yet sold.
    open_marks = []
    if not open_df.empty:
        try:
            live_s = get_live_prices(list(open_df["Ticker"].unique()))
        except Exception:
            live_s = {}
        for _, orow in open_df.iterrows():
            cur_ = live_s.get(orow["Ticker"])
            entry_ = _num(orow.get("Entry"))
            if cur_ is None or not entry_:
                continue
            blended_, unreal_ = mark_open(entry_, orow.get("Side", "Long"), partial_legs(orow), cur_)
            w_ = _num(orow.get("Weight_Pct")) or (100.0 / float(MAX_OPEN_POSITIONS))
            open_marks.append(dict(t=orow["Ticker"], blended=blended_, unreal=unreal_, weight=w_))

    if closed_df.empty:
        tiles = (
            tile("Book Opened", BOOK_OPENED, "tracked from trade #1")
            + tile("Risk Per Trade", RISK_PER_TRADE, "of allocated capital")
            + tile("Max Open", str(MAX_OPEN_POSITIONS), "positions at a time")
            + tile("Record", "0W / 0L", "every result logged, nothing hidden")
        )
        if bench_since_inception is not None:
            tiles += tile("SPX Since Inception", "%+.1f%%" % bench_since_inception, "the benchmark to beat",
                          GREEN if bench_since_inception >= 0 else RED)
    else:
        wins = closed_df[closed_df["Result %"] > 0]
        losses = closed_df[closed_df["Result %"] <= 0]
        n = len(closed_df)
        win_rate = len(wins) / n * 100.0
        avg_w = wins["Result %"].mean() if not wins.empty else 0.0
        avg_l = losses["Result %"].mean() if not losses.empty else 0.0
        total = closed_df["Result %"].sum()

        tiles = tile("Closed Trades", str(n), str(len(wins)) + "W / " + str(len(losses)) + "L")
        # A win rate off a handful of trades is noise, not a track record, so say so.
        if n < 5:
            tiles += tile("Win Rate", "%.0f%%" % win_rate, "only %d trade%s, not meaningful yet" % (n, "" if n == 1 else "s"), MUTED)
        else:
            tiles += tile("Win Rate", "%.0f%%" % win_rate, "across %d closed trades" % n, GREEN if win_rate >= 50 else RED)
        tiles += tile("Avg Winner", "+%.1f%%" % avg_w, "vs %.1f%% avg loser" % avg_l, GREEN)
        tiles += tile("Sum of Results", "%+.1f%%" % total, "closed trades, unweighted", GREEN if total >= 0 else RED)

        if bench_since_inception is not None:
            tiles += tile("SPX Since Inception", "%+.1f%%" % bench_since_inception, "buy and hold, same window",
                          GREEN if bench_since_inception >= 0 else RED)
        if "vs SPX" in closed_df.columns and closed_df["vs SPX"].notna().any():
            avg_alpha = closed_df["vs SPX"].mean()
            beat = int((closed_df["vs SPX"] > 0).sum())
            tiles += tile("Avg Trade vs SPX", "%+.1f%%" % avg_alpha,
                          "beat SPX on %d of %d trades" % (beat, int(closed_df["vs SPX"].notna().sum())),
                          GREEN if avg_alpha >= 0 else RED)
    if open_marks and not closed_df.empty:
        n_o = len(open_marks)
        avg_o = sum(m_["blended"] for m_ in open_marks) / n_o
        prof_o = sum(1 for m_ in open_marks if m_["blended"] > 0)
        tiles += tile("Open Positions", str(n_o), "avg %+.1f%%, %d of %d in profit (marked)" % (avg_o, prof_o, n_o),
                      GREEN if avg_o >= 0 else RED)
        all_res = list(closed_df["Result %"]) + [m_["blended"] for m_ in open_marks]
        avg_all = sum(all_res) / len(all_res)
        tiles += tile("Closed + Open", "%+.1f%%" % avg_all, "avg per trade, %d trades, open ones marked" % len(all_res),
                      GREEN if avg_all >= 0 else RED)
    st.markdown("<div style='display:flex; flex-wrap:wrap;'>" + tiles + "</div>", unsafe_allow_html=True)
    st.divider()

    # ---- Open positions ----
    st.markdown("### Open Positions")
    if open_df.empty:
        st.info("No open positions. New entries appear here the moment the sheet updates.")
    else:
        live = get_live_prices(list(open_df["Ticker"].unique()))

        for _, row in open_df.iterrows():
            tkr, side = row["Ticker"], row["Side"]
            entry, stop = float(row["Entry"]), float(row["Stop"])
            targets = [float(row[t]) for t in ["T1", "T2", "T3"] if t in row and pd.notna(row[t]) and str(row[t]).strip() != ""]
            cur = live.get(tkr)
            sector = clean_str(row.get("Sector"))
            opened = clean_str(row.get("Date_Opened"))
            thesis = clean_str(row.get("Thesis"))

            is_long = side == "Long"
            side_color = GREEN if is_long else RED

            if cur is not None:
                _b = blended_result(row, live=cur)
                pnl = _b if _b is not None else ((cur - entry) / entry * 100.0 if is_long else (entry - cur) / entry * 100.0)
                pnl_color = GREEN if pnl >= 0 else RED
                bench = ""
                d0 = row.get("Date_Opened_dt")
                if bench_hist is not None and pd.notna(d0):
                    p0 = bench_px_on(bench_hist, d0)
                    if p0:
                        bench_r = (float(bench_hist["Close"].iloc[-1]) / p0 - 1.0) * 100.0
                        diff = pnl - bench_r
                        bench = ("<span style='color:" + MUTED + "; font-size:11px; font-weight:400; display:block; text-align:right;'>"
                                 "SPX %+.1f%% &middot; %+.1f%% vs SPX</span>" % (bench_r, diff))
                pnl_html = ("<span style='margin-left:auto; text-align:right;'>"
                            "<span style='font-weight:bold; font-size:16px; color:" + pnl_color + ";'>%+.1f%%</span>" % pnl
                            + bench + "</span>")
            else:
                pnl, pnl_color = None, MUTED
                pnl_html = "<span style='margin-left:auto; color:" + MUTED + "; font-size:12px;'>live price unavailable</span>"

            # Ladder geometry: 0% = stop, 100% = final target
            ladder_html = ""
            if targets:
                last_t = targets[-1]
                span = (last_t - stop) if is_long else (stop - last_t)
                if span and span > 0:
                    def pct(p):
                        raw = ((p - stop) / span * 100.0) if is_long else ((stop - p) / span * 100.0)
                        return max(0.0, min(100.0, raw))
                    def mark(p, label, color, lbl_style=""):
                        return ("<div style='position:absolute; left:" + "%.1f" % pct(p) + "%; top:0; transform:translateX(-50%); text-align:center; width:70px;'>"
                                "<div style='color:" + color + "; font-size:9px; text-transform:uppercase;'>" + label + "</div>"
                                "<div style='width:2px; height:12px; background:" + color + "; margin:2px auto;'></div>"
                                "<div style='color:white; font-size:11px; " + lbl_style + "'>" + ("%g" % p) + "</div></div>")
                    marks = mark(stop, "Stop", RED) + mark(entry, "Entry", "#cccccc")
                    for i, t in enumerate(targets):
                        marks += mark(t, "T" + str(i + 1), GREEN)
                    fill = ""
                    if cur is not None:
                        marks += mark(cur, "Live", pnl_color, "background:#2962ff; border-radius:3px; padding:0 4px; display:inline-block;")
                        a, b = sorted([pct(entry), pct(cur)])
                        fill = "<div style='position:absolute; top:32px; left:" + "%.1f" % a + "%; width:" + "%.1f" % (b - a) + "%; height:4px; background:" + pnl_color + "; border-radius:2px;'></div>"
                    ladder_html = ("<div style='position:relative; height:58px; margin:14px 30px 0;'>"
                                   "<div style='position:absolute; top:32px; left:0; right:0; height:4px; background:#222a38; border-radius:2px;'></div>"
                                   + fill + marks + "</div>")

            chips = "<span style='border:1px solid " + side_color + "; color:" + side_color + "; font-size:10px; padding:2px 8px; border-radius:4px; text-transform:uppercase; margin-right:6px;'>" + side + "</span>"
            if sector:
                chips += "<span style='border:1px solid #444; color:" + MUTED + "; font-size:10px; padding:2px 8px; border-radius:4px; margin-right:6px;'>" + sector + "</span>"
            if opened:
                chips += "<span style='border:1px solid #444; color:" + MUTED + "; font-size:10px; padding:2px 8px; border-radius:4px;'>Opened " + opened + "</span>"
            _taken = sum(w for w, _ in partial_legs(row))
            if _taken > 0:
                chips += ("<span style='border:1px solid " + AMBER + "; color:" + AMBER + "; font-size:10px; "
                          "padding:2px 8px; border-radius:4px; margin-left:6px;'>"
                          + "{:.0f}% taken".format(_taken) + "</span>")

            card = ("<div style='background:" + PANEL + "; border:1px solid " + LINE + "; border-radius:8px; padding:16px 18px; margin-bottom:14px;'>"
                    "<div style='display:flex; align-items:center; flex-wrap:wrap; gap:8px;'>"
                    "<span style='font-size:20px; font-weight:bold; letter-spacing:0.5px;'>" + tkr + "</span>" + chips + pnl_html + "</div>"
                    "<div style='color:" + MUTED + "; font-size:13px; margin-top:6px;'>" + thesis + "</div>"
                    + ladder_html + "</div>")
            st.markdown(card, unsafe_allow_html=True)

    # ---- Rules check (operator only) ----
    # Replays every open position against daily bars using the stop and targets in the sheet, so a
    # stop or target hit while you were away shows up as a lookup instead of being found weeks later.
    try:
        _code = st.secrets.get("SCREENER_PASSCODE", None)
    except Exception:
        _code = None
    operator = False
    if _code:
        operator = reader_switch(st.sidebar.text_input("Operator passcode", type="password", key="scr_pass") == _code)

    SCALE_PLAN = (50, 25, 25)     # share sold at T1, T2, T3; used for the "enter this in the sheet" lines

    def rules_check(row, bars):
        """Walk a position forward from the session after it was opened, using its own stop and targets.

        Daily bars hide the order of events inside a day, so a bar that touches both the stop and a
        target counts as a stop, and a level that price gapped through fills at the open rather than at
        its own price. After T1 the stop moves to breakeven, matching the scale-out rule.
        """
        is_long = str(row.get("Side", "Long")) == "Long"
        entry, stop = _num(row.get("Entry")), _num(row.get("Stop"))
        tg = [x for x in (_num(row.get("T1")), _num(row.get("T2")), _num(row.get("T3"))) if x]
        opened = row.get("Date_Opened_dt")
        out = dict(events=[], stopped=None, hits=0, n_targets=len(tg), last=None, asof=None,
                   no_data=False, no_date=False)
        if opened is None or pd.isna(opened):
            out["no_date"] = True
            return out
        if bars is None or len(bars) == 0 or not entry or not stop:
            out["no_data"] = True
            return out
        out["last"], out["asof"] = float(bars["Close"].iloc[-1]), bars.index[-1].date()
        stop_now = stop
        for d, bar in bars.iterrows():
            if d.date() <= opened.date():
                continue                      # the entry day cannot be told apart from the fill itself
            o, hi, lo = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
            if (lo <= stop_now) if is_long else (hi >= stop_now):
                gapped = (o < stop_now) if is_long else (o > stop_now)
                out["stopped"] = dict(date=d.date(), fill=(o if gapped else stop_now), gapped=gapped,
                                      breakeven=out["hits"] >= 1, level=stop_now)
                return out
            while out["hits"] < len(tg) and ((hi >= tg[out["hits"]]) if is_long else (lo <= tg[out["hits"]])):
                lvl = tg[out["hits"]]
                gapped = (o > lvl) if is_long else (o < lvl)
                out["hits"] += 1
                out["events"].append(dict(label="T%d" % out["hits"], date=d.date(), level=lvl,
                                          fill=(o if gapped else lvl), gapped=gapped))
                if out["hits"] == 1:
                    stop_now = entry
        return out

    def needs_action(res, row):
        """Set what the rules say against what the sheet says. Returns severity, lines to enter, result."""
        rec = partial_legs(row)
        n_rec = len(rec)
        lines, final = [], None
        for k, ev in enumerate(res["events"]):
            if k >= n_rec and k < 2:
                lines.append("Exit%d_Date %s, Exit%d_Price %.2f, Exit%d_Pct %d"
                             % (k + 1, ev["date"].isoformat(), k + 1, ev["fill"], k + 1, SCALE_PLAN[k]))
            if k == 2:
                final = ev
        if res["stopped"]:
            s = res["stopped"]
            lines.append("Status CLOSED, Date_Closed %s, Exit_Price %.2f" % (s["date"].isoformat(), s["fill"]))
            final = dict(date=s["date"], fill=s["fill"])
        elif res["n_targets"] and res["hits"] == res["n_targets"]:
            ev = res["events"][-1]
            lines.append("Status CLOSED, Date_Closed %s, Exit_Price %.2f" % (ev["date"].isoformat(), ev["fill"]))
            final = ev

        result = None
        if lines:
            r2 = row.to_dict() if hasattr(row, "to_dict") else dict(row)
            for k, ev in enumerate(res["events"][:2]):
                if k >= n_rec:
                    r2["Exit%d_Price" % (k + 1)], r2["Exit%d_Pct" % (k + 1)] = ev["fill"], SCALE_PLAN[k]
            if final is not None:
                r2["Exit_Price"] = final["fill"]
                result = blended_result(r2)
        sev = "act" if lines else "ok"
        note = ""
        if (not lines) and n_rec > res["hits"]:
            note = "you took a partial before the rules triggered"
        return dict(sev=sev, lines=lines, result=result, note=note)

    @st.cache_data(ttl=900)
    def get_position_bars(tickers, start_str):
        return fetch_many_ohlc(list(tickers), start_str)

    if operator and not open_df.empty:
        st.markdown("<div class='ns-section' style='margin-top:18px;'>🛡️ Rules Check "
                    "<span style='font-size:12px; font-weight:400; text-transform:none; letter-spacing:0; color:" + MUTED
                    + ";'>&nbsp;operator only, not shown to readers</span></div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "Each open position is replayed against daily bars from the session after it was opened, using the "
                    "stop and targets in your sheet. A bar that touches both the stop and a target counts as a stop, a "
                    "level gapped through fills at the open, and the stop moves to breakeven once T1 prints. It applies "
                    "the Stop in the sheet to the whole period, so if you trail stops by hand, hits before a raise can be "
                    "off. Today's session is included as it stands. Percentages follow the 50 / 25 / 25 plan.</p>",
                    unsafe_allow_html=True)

        starts = open_df["Date_Opened_dt"].dropna() if "Date_Opened_dt" in open_df.columns else pd.Series(dtype="datetime64[ns]")
        if starts.empty:
            st.info("The rules check needs a Date_Opened on each open position.")
        else:
            start_str = (starts.min() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            bars_map = get_position_bars(tuple(sorted(open_df["Ticker"].unique())), start_str)
            if not bars_map:
                st.info("Price history could not be loaded right now. Reload in a minute.")
            else:
                body_rows, n_act = "", 0
                for _, prow in open_df.iterrows():
                    res = rules_check(prow, bars_map.get(prow["Ticker"]))
                    side_txt = str(prow.get("Side", ""))
                    opened_txt = prow["Date_Opened_dt"].strftime("%b %d") if pd.notna(prow.get("Date_Opened_dt")) else "?"
                    if res["no_date"] or res["no_data"]:
                        said = "Needs a Date_Opened" if res["no_date"] else "No price data"
                        body_rows += ("<tr><td style='font-weight:700;'>" + prow["Ticker"] + "</td>"
                                      "<td style='color:" + MUTED + ";'>" + side_txt + "</td>"
                                      "<td style='color:" + MUTED + ";'>" + opened_txt + "</td>"
                                      "<td colspan='6' style='color:" + MUTED + ";'>" + said + "</td></tr>")
                        continue
                    act = needs_action(res, prow)
                    n_act += (act["sev"] == "act")

                    parts = []
                    for ev in res["events"]:
                        parts.append("<span style='color:" + GREEN + ";font-weight:600;'>" + ev["label"] + " "
                                     + ev["date"].strftime("%b %d") + ("</span> <span style='color:" + AMBER
                                                                       + ";'>gap, filled at the open</span>" if ev["gapped"] else "</span>"))
                    if res["stopped"]:
                        s = res["stopped"]
                        parts.append("<span style='color:" + RED + ";font-weight:600;'>"
                                     + ("Breakeven stop " if s["breakeven"] else "Stop ") + s["date"].strftime("%b %d")
                                     + "</span>" + (" <span style='color:" + AMBER + ";'>gapped through, filled at the open</span>"
                                                    if s["gapped"] else ""))
                    said = " then ".join(parts) if parts else "<span style='color:" + MUTED + ";'>Nothing triggered</span>"
                    if act["note"]:
                        said += " <span style='color:" + MUTED + ";'>(" + act["note"] + ")</span>"

                    if act["lines"]:
                        todo = "<br>".join(act["lines"])
                    else:
                        todo = "<span style='color:" + GREEN + ";'>Nothing to do</span>"
                    resv = ("<span style='color:" + (GREEN if act["result"] >= 0 else RED) + ";font-weight:600;'>"
                            + "{:+.1f}%".format(act["result"]) + "</span>") if act["result"] is not None else "<span style='color:" + MUTED + ";'>-</span>"
                    last_txt = "{:,.2f}".format(res["last"]) if res["last"] is not None else "-"
                    body_rows += ("<tr style='" + ("background:rgba(240,185,11,.06);" if act["sev"] == "act" else "") + "'>"
                                  "<td style='font-weight:700;'>" + prow["Ticker"] + "</td>"
                                  "<td style='color:" + MUTED + ";'>" + side_txt + "</td>"
                                  "<td style='color:" + MUTED + ";'>" + opened_txt + "</td>"
                                  "<td style='text-align:right;'>" + "{:,.2f}".format(float(prow["Entry"])) + "</td>"
                                  "<td style='text-align:right;color:" + RED + ";'>" + "{:,.2f}".format(float(prow["Stop"])) + "</td>"
                                  "<td style='text-align:right;'>" + last_txt + "</td>"
                                  "<td>" + said + "</td>"
                                  "<td style='font-size:12.5px;'>" + todo + "</td>"
                                  "<td style='text-align:right;'>" + resv + "</td></tr>")

                total = len(open_df)
                if n_act:
                    st.markdown("<div class='ns-panel' style='border-left:3px solid " + AMBER + ";'><span style='font-size:13.5px;"
                                "color:#cdd8e4;'><strong>" + str(n_act) + " of " + str(total) + " open position"
                                + ("" if total == 1 else "s") + " need" + ("s" if n_act == 1 else "")
                                + " updating.</strong> The rules say a stop or target has traded that the sheet does not show "
                                  "yet. The last column is what each trade would be worth if booked as shown.</span></div>",
                                unsafe_allow_html=True)
                else:
                    st.markdown("<div class='ns-panel' style='border-left:3px solid " + GREEN + ";'><span style='font-size:13.5px;"
                                "color:#cdd8e4;'><strong>All " + str(total) + " open positions are on plan.</strong> "
                                "Nothing has traded through a stop or target that the sheet does not already show.</span></div>",
                                unsafe_allow_html=True)
                st.markdown("<style>.rcx{width:100%;border-collapse:collapse;background:#151b26;border:1px solid #232c3d;"
                            "font-size:13.5px;font-family:'IBM Plex Mono',monospace;}"
                            ".rcx th{font-family:'IBM Plex Sans',sans-serif;font-size:11.5px;text-transform:uppercase;"
                            "letter-spacing:0.8px;color:#a8b6c6;padding:10px 12px;border-bottom:1px solid #232c3d;"
                            "font-weight:600;text-align:left;}"
                            ".rcx td{padding:9px 12px;border-bottom:1px solid #1c2434;color:#e6edf3;vertical-align:top;}"
                            "</style><table class='rcx'><tr><th>Ticker</th><th>Side</th><th>Opened</th>"
                            "<th style='text-align:right;'>Entry</th><th style='text-align:right;'>Stop</th>"
                            "<th style='text-align:right;'>Last</th><th>The rules say</th><th>Enter in the sheet</th>"
                            "<th style='text-align:right;'>If booked</th></tr>" + body_rows + "</table>",
                            unsafe_allow_html=True)

    st.divider()

    # ---- Closed trades ----
    st.markdown("### Closed Trades")
    if closed_df.empty:
        st.markdown("<div style='border:1px dashed #444; border-radius:8px; padding:16px; color:" + MUTED + "; font-size:13px;'>"
                    "The book is brand new, so there are no closed trades yet. Every exit is logged here as it happens, winners and losers alike, starting with trade #1. "
                    "The scoreboard above switches to live performance stats once the first trades close.</div>", unsafe_allow_html=True)
    else:
        cd = closed_df.sort_values("Date_Closed_dt", ascending=False, na_position="last")
        has_spy = "vs SPX" in cd.columns and cd["vs SPX"].notna().any()

        head = ("<tr>"
                "<th style='text-align:left;'>Ticker</th><th style='text-align:left;'>Side</th>"
                "<th style='text-align:right;'>Entry</th><th style='text-align:right;'>Exit</th><th style='text-align:center;'>Legs</th>"
                "<th style='text-align:left;'>Held</th><th style='text-align:right;'>Result</th>")
        if has_spy:
            head += "<th style='text-align:right;'>SPX</th><th style='text-align:right;'>vs SPX</th>"
        head += "</tr>"

        rows_html = ""
        for _, r in cd.iterrows():
            res = r["Result %"]
            res_c = GREEN if res >= 0 else RED
            d0, d1 = r.get("Date_Opened_dt"), r.get("Date_Closed_dt")
            if pd.notna(d0) and pd.notna(d1):
                held = "%s → %s" % (d0.strftime("%b %d"), d1.strftime("%b %d"))
            else:
                held = str(r.get("Date_Closed", ""))
            cells = ("<td style='font-weight:700;'>" + str(r["Ticker"]) + "</td>"
                     "<td style='color:" + MUTED + ";'>" + str(r["Side"]) + "</td>"
                     "<td style='text-align:right;'>" + "{:,.2f}".format(float(r["Entry"])) + "</td>"
                     "<td style='text-align:right;'>" + _avg_exit_txt(r) + "</td>"
                     "<td style='text-align:center;color:" + MUTED + ";'>" + _legs_txt(r) + "</td>"
                     "<td style='color:" + MUTED + ";'>" + held + "</td>"
                     "<td style='text-align:right; font-weight:600; color:" + res_c + ";'>" + "{:+.1f}%".format(res) + "</td>")
            if has_spy:
                sp, al = r.get("SPX %"), r.get("vs SPX")
                if pd.notna(sp):
                    al_c = GREEN if al >= 0 else RED
                    cells += ("<td style='text-align:right; color:" + MUTED + ";'>" + "{:+.1f}%".format(sp) + "</td>"
                              "<td style='text-align:right; font-weight:600; color:" + al_c + ";'>" + "{:+.1f}%".format(al) + "</td>")
                else:
                    cells += "<td style='text-align:right; color:" + MUTED + ";'>-</td><td style='text-align:right; color:" + MUTED + ";'>-</td>"
            rows_html += "<tr>" + cells + "</tr>"

        table = ("<style>"
                 ".ns-tbl{width:100%; border-collapse:collapse; background:#151b26; border:1px solid #232c3d;"
                 " border-radius:8px; overflow:hidden; font-size:14px; font-family:'IBM Plex Mono',monospace;}"
                 ".ns-tbl th{font-family:'IBM Plex Sans',sans-serif; font-size:11.5px; text-transform:uppercase;"
                 " letter-spacing:0.8px; color:#a8b6c6; padding:11px 14px; border-bottom:1px solid #232c3d; font-weight:600;}"
                 ".ns-tbl td{padding:10px 14px; border-bottom:1px solid #1c2434; color:#e6edf3;}"
                 ".ns-tbl tr:last-child td{border-bottom:none;}"
                 "</style><table class='ns-tbl'>" + head + rows_html + "</table>")
        st.markdown(table, unsafe_allow_html=True)
        if has_spy:
            st.caption("SPX shows what the index did over the same dates. "
                       "vs SPX is the difference: the value the trade added over simply owning the index.")

    # ---- Monthly performance vs SPX ----
    st.divider()
    st.markdown("<div class='ns-section'>📈 Performance vs SPX</div>", unsafe_allow_html=True)

    # Every exit is booked in the month it actually happened, so a trade scaled out over two
    # months contributes to both. Only realised exits count: the unsold part of an open
    # position stays out until it is sold.
    def book_leg_contributions(df, default_w):
        """({month: % of book}, number of partial exits that had no usable date)."""
        contribs, undated = {}, 0
        for _, row in df.iterrows():
            status = str(row.get("Status", "")).strip().upper()
            if status not in ("OPEN", "CLOSED"):
                continue
            entry = _num(row.get("Entry"))
            if not entry:
                continue
            side = row.get("Side", "Long")
            w = _num(row.get("Weight_Pct")) or default_w
            closed_dt = row.get("Date_Closed_dt") if status == "CLOSED" else None

            legs = []                                    # (date, % of position sold, price)
            for i in (1, 2):
                px, pc = _num(row.get("Exit%d_Price" % i)), _num(row.get("Exit%d_Pct" % i))
                if px and pc and pc > 0:
                    d = row.get("Exit%d_Date_dt" % i)
                    if d is None or pd.isna(d):
                        d = closed_dt                    # undated partial on a closed trade: use the close
                    legs.append((d, pc, px))
            taken = sum(pc for _, pc, _ in legs)
            final_px = _num(row.get("Exit_Price"))
            if status == "CLOSED" and final_px:
                legs.append((closed_dt, max(0.0, 100.0 - taken), final_px))

            for d, pc, px in legs:
                if d is None or pd.isna(d):
                    undated += 1
                    continue
                m = pd.Timestamp(d).to_period("M")
                contribs[m] = contribs.get(m, 0.0) + leg_return(entry, px, side) * (pc / 100.0) * (w / 100.0)
        return contribs, undated

    default_w = 100.0 / float(MAX_OPEN_POSITIONS)
    for _c in ("Exit1_Date", "Exit2_Date"):
        if _c in book.columns:
            book[_c + "_dt"] = parse_date_col(book[_c])
    leg_contribs, undated_legs = book_leg_contributions(book, default_w)
    book_monthly = pd.Series(leg_contribs, dtype=float).sort_index()

    if not leg_contribs:
        st.markdown("<div style='border:1px dashed #444; border-radius:8px; padding:16px; color:" + MUTED + "; font-size:13.5px;'>"
                    "Monthly performance against SPX appears here once the first exits are booked.</div>", unsafe_allow_html=True)
    else:

        idx_monthly = pd.Series(dtype=float)
        if bench_hist is not None and not bench_hist.empty:
            m_close = bench_hist["Close"].resample("ME").last()
            m_close.index = m_close.index.to_period("M")
            idx_monthly = (m_close.pct_change() * 100.0).dropna()
            first_m = m_close.index.min()
            if inception_dt is not None and pd.notna(inception_dt):
                p0 = bench_px_on(bench_hist, inception_dt)
                if p0 and first_m in m_close.index:
                    idx_monthly.loc[first_m] = (float(m_close.loc[first_m]) / p0 - 1.0) * 100.0
            idx_monthly = idx_monthly.sort_index()

        months = sorted(set(book_monthly.index) | set(idx_monthly.index))
        if months:
            labels = [str(m) for m in months]
            book_vals = [float(book_monthly.get(m, 0.0)) for m in months]
            idx_vals = [float(idx_monthly.get(m, 0.0)) for m in months]
            book_cum, idx_cum, be, ie = [], [], 1.0, 1.0
            for b, i in zip(book_vals, idx_vals):
                be *= (1 + b / 100.0); ie *= (1 + i / 100.0)
                book_cum.append((be - 1) * 100.0); idx_cum.append((ie - 1) * 100.0)

            pc1, pc2 = st.columns(2)
            with pc1:
                f1 = go.Figure()
                f1.add_trace(go.Bar(x=labels, y=idx_vals, name="SPX", marker_color="#7f8c9b"))
                f1.add_trace(go.Bar(x=labels, y=book_vals, name="Swing Book", marker_color=GREEN))
                f1.update_layout(title=dict(text="Month by month", font=dict(size=15, color="white")),
                                 barmode="group", template="plotly_dark", height=330,
                                 paper_bgcolor=BG, plot_bgcolor="#10151f",
                                 margin=dict(l=10, r=10, t=44, b=10),
                                 yaxis=dict(ticksuffix="%", tickfont=dict(size=12)),
                                 xaxis=dict(type="category", tickfont=dict(size=12)),
                                 legend=dict(orientation="h", y=1.0, x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=12)))
                st.plotly_chart(f1, theme=None, use_container_width=True)
            with pc2:
                f2 = go.Figure()
                f2.add_trace(go.Scatter(x=labels, y=idx_cum, name="SPX", mode="lines",
                                        line=dict(color="#7f8c9b", width=2)))
                f2.add_trace(go.Scatter(x=labels, y=book_cum, name="Swing Book", mode="lines",
                                        line=dict(color=GREEN, width=2.6)))
                f2.update_layout(title=dict(text="Cumulative", font=dict(size=15, color="white")),
                                 template="plotly_dark", height=330,
                                 paper_bgcolor=BG, plot_bgcolor="#10151f",
                                 margin=dict(l=10, r=10, t=44, b=10),
                                 yaxis=dict(ticksuffix="%", tickfont=dict(size=12)),
                                 xaxis=dict(type="category", tickfont=dict(size=12)),
                                 legend=dict(orientation="h", y=1.0, x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=12)))
                if open_marks:
                    # the unsold part of open positions at their last price, added to the latest month and compounded
                    u_book = sum(m_["weight"] / 100.0 * m_["unreal"] for m_ in open_marks)
                    be_m = 1.0
                    for b_ in book_vals[:-1]:
                        be_m *= 1 + b_ / 100.0
                    be_m *= 1 + (book_vals[-1] + u_book) / 100.0
                    marked_cum = (be_m - 1) * 100.0
                    f2.add_trace(go.Scatter(x=[labels[-1], labels[-1]], y=[book_cum[-1], marked_cum], mode="lines",
                                            showlegend=False, hoverinfo="skip", line=dict(color=AMBER, width=1.5, dash="dot")))
                    f2.add_trace(go.Scatter(x=[labels[-1]], y=[marked_cum], name="Incl. open positions (marked)", mode="markers",
                                            marker=dict(color=AMBER, size=11, symbol="diamond"),
                                            hovertemplate="Incl. open positions, marked: %{y:+.2f}%<extra></extra>"))
                st.plotly_chart(f2, theme=None, use_container_width=True)

            rows_html = ""
            for lab, b, i, bc, ic in zip(labels, book_vals, idx_vals, book_cum, idx_cum):
                rows_html += ("<tr><td>" + lab + "</td>"
                              "<td style='text-align:right; color:" + (GREEN if i >= 0 else RED) + ";'>" + "{:+.2f}%".format(i) + "</td>"
                              "<td style='text-align:right; font-weight:600; color:" + (GREEN if b >= 0 else RED) + ";'>" + "{:+.2f}%".format(b) + "</td>"
                              "<td style='text-align:right; color:" + MUTED + ";'>" + "{:+.2f}%".format(ic) + "</td>"
                              "<td style='text-align:right; font-weight:600; color:" + (GREEN if bc >= 0 else RED) + ";'>" + "{:+.2f}%".format(bc) + "</td></tr>")
            st.markdown("<table class='ns-tbl'><tr>"
                        "<th style='text-align:left;'>Month</th>"
                        "<th style='text-align:right;'>SPX</th><th style='text-align:right;'>Book</th>"
                        "<th style='text-align:right;'>SPX cum.</th><th style='text-align:right;'>Book cum.</th>"
                        "</tr>" + rows_html + "</table>", unsafe_allow_html=True)

            n_months = len([m for m in months if m in book_monthly.index])
            method = ("Each exit is booked in the month it happened and weighted at {:.1f}% of the book (an equal slice of {} "
                      "maximum positions), so a trade scaled out over two months contributes to both. A leg's contribution is "
                      "its return, times the share of the position sold, times that weight, not the raw trade percentage. "
                      "Only realised exits count: the unsold part of an open position is left out until it is sold, "
                      "and the amber diamond on the cumulative chart adds that part at its latest price, so it moves with the market. "
                      "Uninvested cash earns nothing. SPX is the price index over the same months."
                      ).format(default_w, MAX_OPEN_POSITIONS)
            if n_months < 3:
                method += " With only {} month{} of exits, treat these figures as a starting point rather than a track record.".format(
                    n_months, "" if n_months == 1 else "s")
            if undated_legs:
                method += (" {} partial exit{} on open trades had no Exit date and {} left out of the chart; "
                           "fill in Exit1_Date or Exit2_Date to include {}.").format(
                    undated_legs, "" if undated_legs == 1 else "s", "was" if undated_legs == 1 else "were",
                    "it" if undated_legs == 1 else "them")
            st.markdown("<div class='ns-panel' style='margin-top:10px; border-left:3px solid " + BLUE + ";'>"
                        "<span style='font-size:13px; color:#cdd8e4;'><strong>How this is calculated.</strong> " + method
                        + "</span></div>", unsafe_allow_html=True)

    # ---- Screener shadow book (operator only) ----
    # Every setup the swing screener raises is tracked as if it had been entered, whether or not it was
    # taken, so the strategy's own performance can be read separately from which trades were actually
    # opened. Nothing is stored: the shared rules are replayed over price history each time.
    if operator:
        st.markdown("<div class='ns-section' style='margin-top:26px;'>🎯 Screener Shadow Book "
                    "<span style='font-size:12px; font-weight:400; text-transform:none; letter-spacing:0; color:" + MUTED
                    + ";'>&nbsp;operator only, not shown to readers</span></div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "Every setup the Swing Screener has raised since " + SHADOW_START.strftime("%b %d")
                    + ", tracked whether or not you took it. The screener is <strong>long-only from "
                    + SHORTS_OFF.strftime("%b %d") + "</strong>; shorts raised before then stay here as a record. A setup is entered at the <strong>next open</strong>, but only "
                      "if that open is still inside its Valid open range; otherwise it is recorded as skipped. It is then "
                      "managed by the same stop, breakeven-after-T1 and 50 / 25 / 25 rules as the book above, with the "
                      "screener's public rule set (not any settings tried on the Screener page). Positions are unlimited "
                      "and each trade stands alone, so this measures the strategy, not an account.</p>",
                    unsafe_allow_html=True)

        try:
            _now_et = pd.Timestamp.now(tz="US/Eastern")
        except Exception:
            _now_et = pd.Timestamp.now()
        _live = (_now_et.weekday() < 5) and (9 <= _now_et.hour < 16)
        _today = _now_et.normalize().date()
        _end_str = (pd.Timestamp.now().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        sh_err = None
        try:
            sh_trades = get_shadow_trades(_end_str, _live, _today.isoformat(), SHADOW_CACHE_VERSION)
        except Exception as e_:
            sh_trades, sh_err = None, e_

        if sh_trades is None:
            if sh_err is not None:      # a code problem must not pose as a data problem
                st.warning("The shadow book could not be built: %s: %s" % (type(sh_err).__name__, str(sh_err)[:160]))
            else:
                st.info("Price history could not be loaded right now. Reload in a minute.")
        elif not sh_trades:
            st.info("The screener has not raised a setup since " + SHADOW_START.strftime("%b %d") + ".")
        else:
            S = shadow_summary(sh_trades)
            for x_ in sh_trades:
                x_["mine"] = book_match(x_, book)
            took = sum(1 for x_ in sh_trades if x_["status"] in ("Open", "Closed") and x_["mine"])

            def _sg(v, d=1):
                return ("{:+." + str(d) + "f}").format(v)
            def _r(v, d=2):
                return "n/a" if v is None else (_sg(v, d) + "R")

            def _col(v):
                return MUTED if v is None else (GREEN if v > 0 else RED)
            n_ent = S["entered"]
            tl = tile("Entered", str(n_ent), "%d closed, %d open" % (S["closed"], S["open"]))
            tl += tile("Average R, all trades", _r(S["avg_r_all"]), "open trades marked to the last close", _col(S["avg_r_all"]))
            tl += tile("Net R, all trades", _r(S["total_r_all"], 1) if n_ent else "n/a", "sum over every entered trade",
                       _col(S["total_r_all"]) if n_ent else MUTED)
            tl += tile("Open, in profit", ("%d of %d" % (S["open_profit"], S["open"])) if S["open"] else "n/a",
                       "marked to the last close", (GREEN if S["open_profit"] * 2 >= S["open"] else AMBER) if S["open"] else MUTED)
            tl += tile("Reached T1", "%d of %d" % (S["reached_t1"], n_ent) if n_ent else "n/a", "of trades entered")
            tl += tile("You took", "%d of %d" % (took, n_ent) if n_ent else "n/a", "also opened in your book")
            st.markdown("<div class='ns-row'>" + tl + "</div>", unsafe_allow_html=True)
            lg, sh = S["long"], S["short"]
            tl2 = tile("Longs", _r(lg["avg_r"]), ("%d trades: %d closed, %d open" % (lg["n"], lg["closed"], lg["open"])) if lg["n"] else "no trades",
                       _col(lg["avg_r"]))
            tl2 += tile("Shorts", _r(sh["avg_r"]), ("%d trades: %d closed, %d open" % (sh["n"], sh["closed"], sh["open"])) if sh["n"] else "no trades",
                        _col(sh["avg_r"]))
            tl2 += tile("Closed only", ("%d of %d won" % (S["wins"], S["closed"])) if S["closed"] else "none yet",
                        ("avg %s, skews negative early" % _r(S["avg_r"])) if S["closed"] else "no trade has closed yet", MUTED)
            tl2 += tile("Vs owning SPX", (_sg(S["avg_vs_spx"]) + " pts") if S["avg_vs_spx"] is not None else "n/a",
                        "avg per closed trade", _col(S["avg_vs_spx"]))
            st.markdown("<div class='ns-row' style='margin-top:8px;'>" + tl2 + "</div>", unsafe_allow_html=True)

            notes = []
            sk = [x_ for x_ in sh_trades if x_["status"] == "Skipped"]
            if sk:
                notes.append("<strong>%d skipped</strong> because the next open was outside the valid range: %s."
                             % (len(sk), ", ".join("%s %s (opened %s)" % (x_["t"], x_["signal_date"].strftime("%b %d"),
                                                                           "{:,.2f}".format(x_["entry"])) for x_ in sk[-8:])
                                + (" and %d earlier" % (len(sk) - 8) if len(sk) > 8 else "")))
            if S["pending"]:
                notes.append("<strong>%d pending</strong>: raised at the latest close, entering at the next open if it is "
                             "still in range." % S["pending"])
            if notes:
                st.markdown("<div class='ns-panel' style='border-left:3px solid " + BLUE + ";'><span style='font-size:13.5px;"
                            "color:#cdd8e4;'>" + " ".join(notes) + "</span></div>", unsafe_allow_html=True)

            if n_ent:
                st.markdown(shadow_splits_html(shadow_splits(sh_trades)), unsafe_allow_html=True)

            shown = [x_ for x_ in sh_trades if x_["status"] in ("Pending", "Open", "Closed")]
            shown.sort(key=lambda x_: (0 if x_["status"] in ("Pending", "Open") else 1, -pd.Timestamp(x_["signal_date"]).toordinal()))
            body_h = ""
            for x_ in shown[:40]:
                is_l = x_["side"] == "Long"
                chip = ("<span style='border:1px solid " + AMBER + ";color:" + AMBER + ";font-size:9.5px;font-weight:600;"
                        "padding:1px 6px;border-radius:4px;margin-left:8px;'>YOURS</span>") if x_["mine"] else ""
                if x_["status"] == "Pending":
                    ent_h = "<span style='color:" + MUTED + ";'>next open</span>"
                    out_h = ("<span style='color:" + MUTED + ";'>Pending: enters between " + "{:,.2f}".format(x_["open_lo"])
                             + " and " + "{:,.2f}".format(x_["open_hi"]) + "</span>")
                    ex_h = res_h = r_h = spx_h = "<span style='color:" + MUTED + ";'>-</span>"
                else:
                    ent_h = "{:,.2f}".format(x_["entry"])
                    how = x_["how"]
                    o_col = RED if how == "Stopped out" else (AMBER if how.startswith("Breakeven") else (GREEN if (x_["hits"] >= 1) else TEXT))
                    out_h = "<span style='color:" + o_col + ";font-weight:600;'>" + how + "</span>"
                    ex_h = x_["exit_date"].strftime("%b %d") if x_["exit_date"] else "<span style='color:" + MUTED + ";'>open</span>"
                    res_h = ("<span style='color:" + (GREEN if x_["result"] >= 0 else RED) + ";font-weight:600;'>" + _sg(x_["result"]) + "%</span>"
                             + ("" if x_["status"] == "Closed" else " <span style='color:" + MUTED + ";font-size:11px;'>marked</span>"))
                    r_h = ("<span style='color:" + MUTED + ";'>" + _sg(x_["r_mult"], 2) + "R</span>") if x_.get("r_mult") is not None else "-"
                    spx_h = ("<span style='color:" + MUTED + ";'>" + _sg(x_["spx"]) + "%</span>") if x_.get("spx") is not None else "-"
                body_h += ("<tr><td style='color:" + MUTED + ";'>" + x_["signal_date"].strftime("%b %d") + "</td>"
                           "<td style='font-weight:700;'>" + x_["t"] + chip + "</td>"
                           "<td style='color:" + (GREEN if is_l else RED) + ";'>" + x_["side"] + "</td>"
                           "<td style='text-align:right;'>" + ent_h + "</td>"
                           "<td style='text-align:right;color:" + RED + ";'>" + "{:,.2f}".format(x_["stop"]) + "</td>"
                           "<td style='text-align:right;color:" + GREEN + ";'>" + "{:,.2f}".format(x_["tg"][0]) + "</td>"
                           "<td>" + out_h + "</td><td>" + ex_h + "</td>"
                           "<td style='text-align:right;'>" + res_h + "</td><td style='text-align:right;'>" + r_h + "</td>"
                           "<td style='text-align:right;'>" + spx_h + "</td></tr>")
            st.markdown("<style>.shx{width:100%;border-collapse:collapse;background:#151b26;border:1px solid #232c3d;font-size:13.5px;"
                        "font-family:'IBM Plex Mono',monospace;margin-top:10px;}.shx th{font-family:'IBM Plex Sans',sans-serif;"
                        "font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;color:#a8b6c6;padding:10px 12px;"
                        "border-bottom:1px solid #232c3d;font-weight:600;text-align:left;}.shx td{padding:9px 12px;"
                        "border-bottom:1px solid #1c2434;color:#e6edf3;vertical-align:top;}</style>"
                        "<table class='shx'><tr><th>Signal</th><th>Ticker</th><th>Side</th><th style='text-align:right;'>Entry</th>"
                        "<th style='text-align:right;'>Stop</th><th style='text-align:right;'>T1</th><th>Outcome</th><th>Exit</th>"
                        "<th style='text-align:right;'>Result</th><th style='text-align:right;'>R</th>"
                        "<th style='text-align:right;'>SPX</th></tr>" + body_h + "</table>", unsafe_allow_html=True)
            st.markdown("<p style='color:" + MUTED + "; font-size:12.5px; margin:8px 2px 0 2px;'>"
                        + ("Showing the %d most recent of %d trades. " % (40, len(shown)) if len(shown) > 40 else "")
                        + "Hypothetical: it assumes a fill at the open and treats any bar touching both the stop and a target as "
                          "a stop. It is recomputed from price history each time rather than stored, so a borderline signal "
                          "can shift slightly when a dividend adjusts old prices, and with this method the record reaches back "
                          "about six months. R is the result divided by the risk from the actual fill to the stop. "
                          "Closed-only figures skew negative while a book is young, because stops resolve in days and winners "
                          "take weeks; the all-trades figures count open trades at their last close. "
                          "<strong>YOURS</strong> marks a name your book opened within a week of the signal. "
                          "Vs owning SPX is the trade's result minus the index over the same days.</p>", unsafe_allow_html=True)

            # ---- Two records side by side: what the screener raised, and what you chose to take ----
            # The screener's record above counts every setup whether or not you took it. This splits that record by
            # your decision and sets your own book beside it, so your judgment is measured separately from the rules.
            ent = [x_ for x_ in sh_trades if x_["status"] in ("Open", "Closed") and x_.get("r_mult") is not None]
            took_l = [x_ for x_ in ent if x_["mine"]]
            pass_l = [x_ for x_ in ent if not x_["mine"]]

            def _avg(v_):
                v_ = [a_ for a_ in v_ if a_ is not None]
                return (sum(v_) / len(v_)) if v_ else None

            def _from_screener(tkr, d_):
                if d_ is None or pd.isna(d_):
                    return False
                d_ = pd.Timestamp(d_).normalize()
                return any(x_["t"] == tkr and pd.Timestamp(x_["signal_date"]) <= d_ <= pd.Timestamp(x_["signal_date"]) + pd.Timedelta(days=7)
                           for x_ in sh_trades)

            mine_rows = book[book["Date_Opened_dt"] >= SHADOW_START] if "Date_Opened_dt" in book.columns else book.iloc[0:0]
            try:
                _lv = get_live_prices(list(mine_rows[mine_rows["Status"] == "OPEN"]["Ticker"].unique())) if len(mine_rows) else {}
            except Exception:
                _lv = {}
            own, own_scr = [], []
            for _, row_ in mine_rows.iterrows():
                is_open = row_["Status"] == "OPEN"
                res_ = blended_result(row_, live=_lv.get(row_["Ticker"])) if is_open else blended_result(row_)
                if is_open and _lv.get(row_["Ticker"]) is None:
                    res_ = None
                e_, s_ = _num(row_.get("Entry")), _num(row_.get("Stop"))
                rk_ = (abs(e_ - s_) / e_ * 100.0) if (e_ and s_ and abs(e_ - s_) > 1e-9) else None
                item = dict(t=row_["Ticker"], res=res_, r=((res_ / rk_) if (res_ is not None and rk_) else None), open=is_open)
                (own_scr if _from_screener(row_["Ticker"], row_.get("Date_Opened_dt")) else own).append(item)

            st.markdown("<div class='ns-section' style='margin-top:26px;'>&#9878;&#65039; Your Judgment vs The Screener "
                        "<span style='font-size:12px; font-weight:400; text-transform:none; letter-spacing:0; color:" + MUTED
                        + ";'>&nbsp;operator only</span></div>", unsafe_allow_html=True)
            a_t, a_p = _avg([x_["r_mult"] for x_ in took_l]), _avg([x_["r_mult"] for x_ in pass_l])
            a_o = _avg([x_["res"] for x_ in own])
            a_or = _avg([x_["r"] for x_ in own])
            a_s = _avg([x_["res"] for x_ in own_scr])
            tj = tile("Screener trades you took", _r(a_t), "%d trade%s, by the screener's rules" % (len(took_l), "" if len(took_l) == 1 else "s"), _col(a_t))
            tj += tile("Screener trades you passed on", _r(a_p), "%d trade%s, by the screener's rules" % (len(pass_l), "" if len(pass_l) == 1 else "s"), _col(a_p))
            tj += tile("Your filter's edge", (_sg(a_t - a_p, 2) + "R") if (a_t is not None and a_p is not None) else "n/a",
                       "took minus passed: above zero means your picks beat the ones you skipped",
                       _col(a_t - a_p) if (a_t is not None and a_p is not None) else MUTED)
            tj += tile("Your own ideas", (_sg(a_o) + "%") if a_o is not None else "n/a",
                       ("%d trade%s not raised by the screener%s" % (len(own), "" if len(own) == 1 else "s",
                        (", " + _r(a_or) + " avg") if a_or is not None else "")) if own else "every trade since " + SHADOW_START.strftime("%b %d") + " came from the screener",
                       _col(a_o))
            tj += tile("Screener names, your way", (_sg(a_s) + "%") if a_s is not None else "n/a",
                       "%d trade%s: your actual entries, exits and size of move" % (len(own_scr), "" if len(own_scr) == 1 else "s"), _col(a_s))
            st.markdown("<div class='ns-row'>" + tj + "</div>", unsafe_allow_html=True)
            st.markdown("<p style='color:" + MUTED + "; font-size:12.5px; margin:8px 2px 0 2px;'>"
                        "Two separate records. <strong>The screener's</strong> (the shadow book above) counts every setup it raised, "
                        "entered at the next open and managed by the rules, whether or not you took it. <strong>Yours</strong> is the "
                        "Swing Book: what you actually entered after your own technical read. The first three tiles use the screener's "
                        "yardstick for both groups, so <strong>Your filter's edge</strong> isolates your selection: are the setups you "
                        "accept better than the ones you pass on? The last two are your real results since "
                        + SHADOW_START.strftime("%b %d") + ", open trades marked to the current price, split by whether the screener "
                        "raised the name within a week before you opened it. R on your own trades uses the Stop column as entered, "
                        "so it reads high if that stop has since been moved up. Early on these are a handful of trades each: "
                        "a direction to watch, not a verdict.</p>", unsafe_allow_html=True)

        # ---- Shadow backtest (operator only, clearly labelled) ----
        # The same replay and rules as the shadow book above, run over older history and stopped the day before the
        # live book starts, so it never mixes with the live record. It only runs when asked: years of history for the
        # whole universe take a while to download.
        st.markdown("<div class='ns-section' style='margin-top:30px;'>🧪 Shadow Backtest "
                    "<span style='font-size:12px; font-weight:400; text-transform:none; letter-spacing:0; color:" + AMBER
                    + ";'>&nbsp;BACKTEST, not live results</span></div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 10px 2px;'>"
                    "The shadow book's exact rules replayed further back, ending " + (SHADOW_START - pd.Timedelta(days=1)).strftime("%b %d, %Y")
                    + ", the day before the live record starts. The point is to see trades the live book has not met yet, "
                      "above all <strong>shorts while SPX is below its 8 and 21 EMAs</strong>. Nothing here is added to the live "
                      "figures above.</p>", unsafe_allow_html=True)

        bt_c1, bt_c2 = st.columns([3, 1])
        with bt_c1:
            bt_label = st.selectbox("Backtest period", list(BACKTEST_STARTS.keys()), key="bt_period")
        with bt_c2:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Run backtest", key="bt_run", use_container_width=True):
                st.session_state["bt_ran"] = bt_label

        @st.cache_data(ttl=6 * 3600, show_spinner="Downloading years of history and replaying the screener (a minute or two)...")
        def get_backtest_trades(start_iso, end_str, today_iso, live, code_version, variant=""):
            start_ts = pd.Timestamp(start_iso)
            # enough calendar days before the first signal for the 160-session lookback the live screener has
            days = int((pd.Timestamp(end_str) - start_ts).days) + 420
            data = get_universe_ohlc(tuple(UNIVERSE), end_str, days)
            if not data:
                return None
            if live:
                data = {t_: (d_.iloc[:-1] if len(d_) and d_.index[-1].date().isoformat() == today_iso else d_)
                        for t_, d_ in data.items()}
            sx_ = fetch_history("^SPX", start=(start_ts - pd.Timedelta(days=420)).strftime("%Y-%m-%d"),
                                end=end_str, interval="1d")
            if sx_ is None or len(sx_) < 70:
                return None
            P_ = dict(SCREEN_RULES_V1, **RULE_VARIANTS[variant]) if variant else SCREEN_DEFAULTS
            if P_.get("universe") == "wide":
                more = get_universe_ohlc(tuple(sorted(EXTRA_SECTORS)), end_str, days)
                data = dict(data, **{t_: d_ for t_, d_ in (more or {}).items()})
                if live:
                    data = {t_: (d_.iloc[:-1] if len(d_) and d_.index[-1].date().isoformat() == today_iso else d_)
                            for t_, d_ in data.items()}
            grp = None
            if P_.get("ema8") or P_.get("group_filter"):
                gd = get_universe_ohlc(tuple(["SPY"] + [g_[1] for g_ in ROTATION_GROUPS]), end_str, days)
                grp = {t_: _daily_by_date(d_) for t_, d_ in (gd or {}).items()}
            return shadow_replay(data, sx_, P_, start_ts, end_date=SHADOW_START - pd.Timedelta(days=1),
                                 shorts_before=(pd.Timestamp(start_iso) if variant else None),
                                 groups=grp, extra_sectors=EXTRA_SECTORS)

        bt_choice = st.session_state.get("bt_ran")
        if bt_choice not in BACKTEST_STARTS:
            st.markdown("<p style='color:" + MUTED + "; font-size:13px; margin:2px;'>Pick a period and press "
                        "<strong>Run backtest</strong>. The first run takes a minute or two; after that it is kept for six hours.</p>",
                        unsafe_allow_html=True)
        else:
            bt_err = None
            try:
                bt_trades = get_backtest_trades(BACKTEST_STARTS[bt_choice], _end_str, _today.isoformat(), _live,
                                                SHADOW_CACHE_VERSION)
            except Exception as e_:
                bt_trades, bt_err = None, e_
            if bt_trades is None:
                if bt_err is not None:
                    st.warning("The backtest could not be built: %s: %s" % (type(bt_err).__name__, str(bt_err)[:160]))
                else:
                    st.info("Price history could not be loaded right now. Try again in a minute.")
            elif not [x_ for x_ in bt_trades if x_["status"] in ("Open", "Closed")]:
                st.info("The rules raised no enterable setups in that period.")
            else:
                def _bsg(v, d=1):
                    return ("{:+." + str(d) + "f}").format(v)
                def _br(v, d=2):
                    return "n/a" if v is None else (_bsg(v, d) + "R")
                def _bcol(v):
                    return MUTED if v is None else (GREEN if v > 0 else RED)

                bt_from = pd.Timestamp(BACKTEST_STARTS[bt_choice]).strftime("%b %d, %Y")
                bt_to = (SHADOW_START - pd.Timedelta(days=1)).strftime("%b %d, %Y")
                st.markdown("<div class='ns-panel' style='border-left:3px solid " + AMBER + ";'><span style='font-size:13.5px;color:#cdd8e4;'>"
                            "<strong style='color:" + AMBER + ";'>BACKTEST.</strong> Setups raised " + bt_from + " to " + bt_to
                            + ", managed with the live rules. Hypothetical results on today's universe; see the notes below.</span></div>",
                            unsafe_allow_html=True)
                st.markdown("<style>.ns-tbl{width:100%;border-collapse:collapse;background:#151b26;border:1px solid #232c3d;"
                            "font-size:14px;font-family:'IBM Plex Mono',monospace;}.ns-tbl th{font-family:'IBM Plex Sans',sans-serif;"
                            "font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;color:#a8b6c6;padding:11px 14px;"
                            "border-bottom:1px solid #232c3d;font-weight:600;}.ns-tbl td{padding:10px 14px;border-bottom:1px solid #1c2434;"
                            "color:#e6edf3;}.shx{width:100%;border-collapse:collapse;background:#151b26;border:1px solid #232c3d;"
                            "font-size:13.5px;font-family:'IBM Plex Mono',monospace;margin-top:10px;}.shx th{font-family:'IBM Plex Sans',sans-serif;"
                            "font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;color:#a8b6c6;padding:10px 12px;"
                            "border-bottom:1px solid #232c3d;font-weight:600;text-align:left;}.shx td{padding:9px 12px;"
                            "border-bottom:1px solid #1c2434;color:#e6edf3;vertical-align:top;}</style>", unsafe_allow_html=True)
                B = shadow_summary(bt_trades)
                b_ent = B["entered"]
                tl = tile("Entered", str(b_ent), "%d closed, %d open" % (B["closed"], B["open"]))
                tl += tile("Average R, all trades", _br(B["avg_r_all"]), "open trades marked to the last close", _bcol(B["avg_r_all"]))
                tl += tile("Net R, all trades", _br(B["total_r_all"], 1), "sum over every entered trade", _bcol(B["total_r_all"]))
                tl += tile("Closed, won", ("%d of %d" % (B["wins"], B["closed"])) if B["closed"] else "none",
                           ("%.0f%% win rate" % B["win_rate"]) if B["win_rate"] is not None else "", MUTED)
                tl += tile("Reached T1", "%d of %d" % (B["reached_t1"], b_ent), "of trades entered")
                st.markdown("<div class='ns-row'>" + tl + "</div>", unsafe_allow_html=True)

                # the question this backtest exists for: shorts by SPX regime (8 / 21 EMA), next to longs for comparison
                b_ent_list = [x_ for x_ in bt_trades if x_["status"] in ("Open", "Closed")]
                def _cell(side, reg):
                    sub = [x_ for x_ in b_ent_list if x_["side"] == side and x_.get("spx_reg") == reg]
                    rs_ = [x_["r_mult"] for x_ in sub if x_.get("r_mult") is not None]
                    avg = sum(rs_) / len(rs_) if rs_ else None
                    stp = sum(1 for x_ in sub if x_["status"] == "Closed" and x_["hits"] == 0)
                    sub_txt = ("%d trades, %d stopped out, net %s" % (len(sub), stp, _br(sum(rs_), 1))) if sub else "no trades"
                    return avg, sub_txt
                tl2 = ""
                for side, reg, lab in (("Short", "bear", "Shorts, SPX bearish (below 21)"), ("Short", "lean", "Shorts, SPX bearish lean"),
                                       ("Short", "bull", "Shorts, SPX bullish (above 8)"), ("Long", "bull", "Longs, SPX bullish (above 8)")):
                    avg, sub_txt = _cell(side, reg)
                    tl2 += tile(lab, _br(avg), sub_txt, _bcol(avg))
                st.markdown("<div class='ns-row' style='margin-top:8px;'>" + tl2 + "</div>", unsafe_allow_html=True)

                # what-ifs on the same trades: drop shorts, or keep only the shorts your regime read would allow
                def _net(sub):
                    rs_ = [x_["r_mult"] for x_ in sub if x_.get("r_mult") is not None]
                    return (sum(rs_), (sum(rs_) / len(rs_) if rs_ else None), len(sub))
                longs_ = [x_ for x_ in b_ent_list if x_["side"] == "Long"]
                tl3 = ""
                for lab, sub in (("As tested, longs and all shorts", b_ent_list),
                                 ("Longs only", longs_),
                                 ("Longs + shorts only when bearish", longs_ + [x_ for x_ in b_ent_list if x_["side"] == "Short" and x_.get("spx_reg") == "bear"]),
                                 ("Longs + shorts on lean or bearish", longs_ + [x_ for x_ in b_ent_list if x_["side"] == "Short" and x_.get("spx_reg") in ("bear", "lean")])):
                    tot, avg, n_ = _net(sub)
                    tl3 += tile(lab, _br(tot, 1), "%d trades, avg %s" % (n_, _br(avg)), _bcol(tot))
                st.markdown("<div style='font-size:11.5px;text-transform:uppercase;letter-spacing:1px;color:" + MUTED + ";margin:16px 0 4px 2px;'>"
                            "What if: net R on the same trades</div><div class='ns-row'>" + tl3 + "</div>", unsafe_allow_html=True)

                st.markdown(shadow_splits_html(shadow_splits(bt_trades)), unsafe_allow_html=True)

                # by calendar year of the signal, so one good or bad stretch cannot hide inside the total
                yrs = sorted({x_["signal_date"].year for x_ in b_ent_list})
                yb = ""
                for y_ in yrs:
                    for side in ("Long", "Short"):
                        sub = [x_ for x_ in b_ent_list if x_["signal_date"].year == y_ and x_["side"] == side]
                        if not sub:
                            continue
                        rs_ = [x_["r_mult"] for x_ in sub if x_.get("r_mult") is not None]
                        avg = sum(rs_) / len(rs_) if rs_ else None
                        below = sum(1 for x_ in sub if x_.get("spx_reg") == "bear")
                        yb += ("<tr><td>" + str(y_) + "</td><td style='color:" + (GREEN if side == "Long" else RED) + ";'>" + side + "s</td>"
                               "<td style='text-align:right;'>" + str(len(sub)) + "</td><td style='text-align:right;'>" + str(below) + "</td>"
                               "<td style='text-align:right;'>" + str(sum(1 for x_ in sub if x_["hits"] >= 1)) + "</td>"
                               "<td style='text-align:right;font-weight:600;color:" + _bcol(avg) + ";'>" + _br(avg) + "</td>"
                               "<td style='text-align:right;font-weight:600;color:" + _bcol(sum(rs_) if rs_ else None) + ";'>"
                               + _br(sum(rs_) if rs_ else None, 1) + "</td></tr>")
                st.markdown("<div style='font-size:11.5px;text-transform:uppercase;letter-spacing:1px;color:" + MUTED + ";margin:16px 0 4px 2px;'>"
                            "Year by year</div><table class='ns-tbl'><tr><th style='text-align:left;'>Year</th><th style='text-align:left;'>Side</th>"
                            "<th style='text-align:right;'>Entered</th><th style='text-align:right;'>SPX bearish (below 21)</th>"
                            "<th style='text-align:right;'>Reached T1</th><th style='text-align:right;'>Avg R</th>"
                            "<th style='text-align:right;'>Net R</th></tr>" + yb + "</table>", unsafe_allow_html=True)

                # the short trades taken while SPX was bearish (below its 21 EMA), newest first
                sb = sorted([x_ for x_ in b_ent_list if x_["side"] == "Short" and x_.get("spx_reg") == "bear"],
                            key=lambda x_: x_["signal_date"], reverse=True)
                if sb:
                    rows = ""
                    for x_ in sb[:40]:
                        how = x_["how"]
                        o_col = RED if how == "Stopped out" else (AMBER if how.startswith("Breakeven") else (GREEN if x_["hits"] >= 1 else TEXT))
                        rows += ("<tr><td style='color:" + MUTED + ";'>" + x_["signal_date"].strftime("%b %d, %Y") + "</td>"
                                 "<td style='font-weight:700;'>" + x_["t"] + "</td><td style='color:" + MUTED + ";'>" + x_["sec"] + "</td>"
                                 "<td style='text-align:right;'>" + "{:,.2f}".format(x_["entry"]) + "</td>"
                                 "<td style='color:" + o_col + ";font-weight:600;'>" + how + "</td>"
                                 "<td>" + (x_["exit_date"].strftime("%b %d, %Y") if x_["exit_date"] else "open") + "</td>"
                                 "<td style='text-align:right;color:" + (GREEN if x_["result"] >= 0 else RED) + ";font-weight:600;'>" + _bsg(x_["result"]) + "%</td>"
                                 "<td style='text-align:right;color:" + MUTED + ";'>" + (_br(x_["r_mult"]) if x_.get("r_mult") is not None else "-") + "</td></tr>")
                    st.markdown("<div style='font-size:11.5px;text-transform:uppercase;letter-spacing:1px;color:" + MUTED + ";margin:16px 0 4px 2px;'>"
                                "Shorts taken while SPX was bearish (below its 21 EMA)</div><table class='shx'><tr><th>Signal</th><th>Ticker</th><th>Sector</th>"
                                "<th style='text-align:right;'>Entry</th><th>Outcome</th><th>Exit</th><th style='text-align:right;'>Result</th>"
                                "<th style='text-align:right;'>R</th></tr>" + rows + "</table>"
                                + ("<p style='color:" + MUTED + ";font-size:12px;margin:6px 2px 0 2px;'>Showing the 40 most recent of %d.</p>" % len(sb)
                                   if len(sb) > 40 else ""), unsafe_allow_html=True)

                # the entry rule itself: what the skipped setups (longs) would have done if taken at that open anyway
                skl = [x_ for x_ in bt_trades if x_["side"] == "Long" and x_["status"] == "Skipped"]
                if skl:
                    def _wi(sub):
                        rr_ = [x_["what_if_r"] for x_ in sub if x_.get("what_if_r") is not None]
                        return (len(sub), (sum(rr_) / len(rr_) if rr_ else None), sum(rr_),
                                (sum(1 for x_ in sub if (x_.get("what_if_hits") or 0) >= 1) / len(rr_) * 100.0 if rr_ else None))
                    ent_l = [x_ for x_ in b_ent_list if x_["side"] == "Long"]
                    rl_ = [x_["r_mult"] for x_ in ent_l if x_.get("r_mult") is not None]
                    tl4 = tile("Longs taken", _br(sum(rl_) / len(rl_) if rl_ else None),
                               "%d entered, net %s" % (len(ent_l), _br(sum(rl_), 1)), _bcol(sum(rl_) if rl_ else None))
                    for lab, sub in (("Skipped: gapped above", [x_ for x_ in skl if x_.get("gap") == "above"]),
                                     ("Skipped: opened below range", [x_ for x_ in skl if x_.get("gap") == "below" and not x_.get("beyond_stop")])):
                        n_, a_, t_, h_ = _wi(sub)
                        tl4 += tile(lab, _br(a_), ("%d setups, net %s if taken, %s reached T1" % (n_, _br(t_, 1), ("%.0f%%" % h_) if h_ is not None else "n/a"))
                                    if n_ else "none", _bcol(a_))
                    n_bs = sum(1 for x_ in skl if x_.get("beyond_stop"))
                    tl4 += tile("Opened past the stop", str(n_bs), "no trade possible", MUTED)
                    st.markdown("<div style='font-size:11.5px;text-transform:uppercase;letter-spacing:1px;color:" + MUTED + ";margin:16px 0 4px 2px;'>"
                                "Skipped setups: what if they had been taken at the open anyway? (longs)</div><div class='ns-row'>" + tl4 + "</div>"
                                "<p style='color:" + MUTED + ";font-size:12.5px;margin:6px 2px 0 2px;'>A skipped setup opened outside its valid range. "
                                "Here it is entered at that open regardless and managed with the same stop, targets and exits. Its R is measured "
                                "against the risk planned at the signal close, so a gap does not inflate it. If a skipped group beats the longs "
                                "taken, the entry rule is turning away good trades.</p>", unsafe_allow_html=True)

                st.markdown("<p style='color:" + MUTED + "; font-size:12.5px; margin:10px 2px 0 2px;'>"
                            "<strong>Read this as a backtest, not a track record.</strong> It runs on today's universe list, so names "
                            "that fell out of the large-cap list (or were not public yet) are handled as if you knew the list in "
                            "advance, which flatters longs in particular. Sector labels are today's. Prices are adjusted for "
                            "splits and dividends, fills are at the open with no commissions or slippage, positions are unlimited "
                            "and each trade stands alone. Trades raised before " + SHADOW_START.strftime("%b %d") + " that are still "
                            "running are marked to the last close.</p>", unsafe_allow_html=True)

        # ---- Rule comparison: the same backtest under each candidate rule change, longs only ----
        st.markdown("<div class='ns-section' style='margin-top:26px;'>⚖️ Rule Changes Compared "
                    "<span style='font-size:12px; font-weight:400; text-transform:none; letter-spacing:0; color:" + AMBER
                    + ";'>&nbsp;BACKTEST, longs only</span></div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 10px 2px;'>The backtest above, rerun "
                    "with each proposed rule change: how far the targets may be, how wide the entry range may be, and how the runner "
                    "exits after T1. Same period ("
                    + bt_label.split(" (")[0].lower() + "), same exits. Shorts are left out because the screener is long-only.</p>",
                    unsafe_allow_html=True)
        cmp_group = st.radio("Compare", list(RULE_GROUPS), horizontal=True, key="bt_cmp_group")
        if st.button("Compare rule changes", key="bt_cmp"):
            st.session_state["bt_cmp_for"] = bt_label
        cmp_for = st.session_state.get("bt_cmp_for")
        _live_name = [v_ for v_ in RULE_VARIANTS if v_.startswith("Combined (live")][0]
        if RULE_GROUPS[cmp_group]:            # entry quality: the live rules, then each filter on top of them
            cmp_names = [_live_name] + [v_ for v_ in RULE_VARIANTS if v_.startswith(RULE_GROUPS[cmp_group])]
        else:
            cmp_names = [v_ for v_ in RULE_VARIANTS if not v_.startswith(("Live + ", "Wider + "))]
        if cmp_for in BACKTEST_STARTS:
            rows_c = []
            prog = st.progress(0.0, text="Replaying each rule set...")
            for k_, vname in enumerate(cmp_names):
                try:
                    vt = get_backtest_trades(BACKTEST_STARTS[cmp_for], _end_str, _today.isoformat(), _live,
                                             SHADOW_CACHE_VERSION, vname)
                except Exception as e_:
                    vt = None
                prog.progress((k_ + 1) / len(cmp_names), text="Replayed: " + vname)
                if not vt:
                    rows_c.append((vname, None))
                    continue
                lg = [x_ for x_ in vt if x_["side"] == "Long"]
                ent = [x_ for x_ in lg if x_["status"] in ("Open", "Closed")]
                rs_ = [x_["r_mult"] for x_ in ent if x_.get("r_mult") is not None]
                cl_ = [x_ for x_ in ent if x_["status"] == "Closed"]
                t1d = sorted((x_["tg"][0] / x_["signal_px"] - 1.0) * 100.0 for x_ in lg if x_.get("tg"))
                t2d = sorted((x_["tg"][1] / x_["signal_px"] - 1.0) * 100.0 for x_ in lg if len(x_.get("tg") or []) > 1)
                t2far = sum(1 for x_ in lg if any((g_ / x_["signal_px"] - 1.0) * 100.0 > 25.0 for g_ in (x_.get("tg") or [])))
                e8_ = [x_ for x_ in ent if x_.get("kind") == "8EMA"]
                e8r = [x_["r_mult"] for x_ in e8_ if x_.get("r_mult") is not None]
                wide_ = sum(1 for x_ in ent if x_["t"] in EXTRA_SECTORS)
                wid = sorted((x_["open_hi"] - x_["open_lo"]) / x_["signal_px"] * 100.0 for x_ in lg)
                rows_c.append((vname, dict(sig=len(lg), ent=len(ent), skip=sum(1 for x_ in lg if x_["status"] == "Skipped"),
                                           win=(sum(1 for x_ in cl_ if x_["result"] > 0) / len(cl_) * 100.0 if cl_ else None),
                                           t1=(sum(1 for x_ in ent if x_["hits"] >= 1) / len(ent) * 100.0 if ent else None),
                                           avg=(sum(rs_) / len(rs_) if rs_ else None), net=sum(rs_),
                                           t1d=(t1d[len(t1d) // 2] if t1d else None), wid=(wid[len(wid) // 2] if wid else None),
                                           t2d=(t2d[len(t2d) // 2] if t2d else None), far=t2far,
                                           e8=("%d · %s" % (len(e8_), ("{:+.2f}R".format(sum(e8r) / len(e8r)) if e8r else "n/a")) if e8_ else "-"),
                                           wide=wide_)))
            prog.empty()
            def _rc(v, fmt, good=None):
                if v is None:
                    return "<td style='text-align:right;color:" + MUTED + ";'>n/a</td>"
                col = TEXT if good is None else (GREEN if v >= good else RED)
                return "<td style='text-align:right;color:" + col + ";'>" + fmt.format(v) + "</td>"
            body_c = ""
            for vname, m_ in rows_c:
                if m_ is None:
                    body_c += "<tr><td>" + vname + "</td><td colspan='12' style='color:" + MUTED + ";'>could not be built</td></tr>"
                    continue
                body_c += ("<tr><td style='font-weight:" + ("700" if vname.startswith("Combined") else "400") + ";'>" + vname + "</td>"
                           + _rc(m_["ent"], "{:d}") + _rc(m_["skip"], "{:d}") + _rc(m_["win"], "{:.0f}%") + _rc(m_["t1"], "{:.0f}%")
                           + _rc(m_["avg"], "{:+.2f}R", 0.0) + _rc(m_["net"], "{:+.1f}R", 0.0)
                           + _rc(m_["t1d"], "{:.1f}%") + _rc(m_["t2d"], "{:.1f}%") + _rc(m_["far"], "{:d}")
                           + _rc(m_["wid"], "{:.1f}%")
                           + "<td style='text-align:right;'>" + m_["e8"] + "</td>" + _rc(m_["wide"], "{:d}") + "</tr>")
            st.markdown("<table class='ns-tbl'><tr><th style='text-align:left;'>Rule set</th><th style='text-align:right;'>Entered</th>"
                        "<th style='text-align:right;'>Skipped</th><th style='text-align:right;'>Closed in profit</th>"
                        "<th style='text-align:right;'>Reached T1</th><th style='text-align:right;'>Avg R</th>"
                        "<th style='text-align:right;'>Net R</th><th style='text-align:right;'>Typical T1 away</th>"
                        "<th style='text-align:right;'>Typical T2 away</th><th style='text-align:right;'>Setups with a target 25%+ away</th>"
                        "<th style='text-align:right;'>Typical entry range</th><th style='text-align:right;'>8 EMA trades · avg R</th>"
                        "<th style='text-align:right;'>Trades in added names</th></tr>" + body_c + "</table>"
                        "<p style='color:" + MUTED + "; font-size:12.5px; margin:8px 2px 0 2px;'>Typical means the median setup. "
                        "<strong>T1 away</strong> is T1's distance above the signal close; <strong>entry range</strong> is the width "
                        "of the valid open range as a share of price. A target 25%+ away is the stale-high problem (any of T1 to T3). A strong group beat SPY over the last month and closed above its own 50MA on the signal day. The bigger universe adds about 250 liquid mid and small caps; it is today's list of survivors, so it flatters those rows more than the others. Skipped setups opened outside their range. The same "
                        "backtest caveats apply: today's universe, no costs, unlimited positions.</p>", unsafe_allow_html=True)

    st.markdown("<p style='color:" + MUTED + "; font-size:11px; text-align:center; margin-top:18px;'>"
                "This is not trading advice. This is purely for information/education. Positions reflect the author's own tracking portfolio.</p>", unsafe_allow_html=True)


# ==========================================
# PAGE 3: WEEKLY RECAP (auto-generated)
# ==========================================
elif page_selection == "Weekly Recap":

    st.title("Next Step Trading: The Tape Report")
    # Research sections (session blocks, full sector and mover boards, shorts, does-strength-carry) are operator only:
    # readers get the map, the proof and the longs that can still set up.
    try:
        _code = st.secrets.get("SCREENER_PASSCODE", None)
    except Exception:
        _code = None
    operator = reader_switch(bool(_code) and (st.sidebar.text_input("Operator passcode", type="password", key="scr_pass") == _code))
    _title_ph = st.empty()   # product name is appended once the selection is known

    # Sector ETFs and the movers watchlist are fixed, so this page needs no weekly upkeep.
    SECTORS = {"XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Health Care",
               "XLY": "Cons. Disc.", "XLP": "Cons. Staples", "XLI": "Industrials",
               "XLB": "Materials", "XLRE": "Real Estate", "XLU": "Utilities", "XLC": "Comm. Svcs"}
    WATCHLIST = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "NFLX",
                 "JPM", "GS", "BAC", "V", "MA", "XOM", "CVX", "COP", "UNH", "LLY", "JNJ", "MRK",
                 "CAT", "BA", "GE", "WMT", "COST", "HD", "PG", "KO", "DIS", "CRM", "ORCL", "PLTR"]

    # Asset registry: add a row here to support another product later.
    # "peer" is the counterpart shown in the comparison tile; "futures" adds an overnight session block.
    WEEKLY_ASSETS = {
        "S&P 500 Index (SPX)":   dict(yf="^SPX",  sheet="^SPX",  label="SPX", peer="^NDX", peer_label="NDX", futures=False),
        "E-mini S&P (ES_F)":     dict(yf="ES=F",  sheet="ES=F",  label="ES",  peer="NQ=F", peer_label="NQ",  futures=True),
        "Nasdaq 100 (NDX)":      dict(yf="^NDX",  sheet="^NDX",  label="NDX", peer="^SPX", peer_label="SPX", futures=False),
        "Nasdaq Futures (NQ_F)": dict(yf="NQ=F",  sheet="NQ=F",  label="NQ",  peer="ES=F", peer_label="ES",  futures=True),
    }

    wk_col1, wk_col2 = st.columns([1, 2])
    with wk_col1:
        week_choice = st.radio("Week:", ["This week", "Last week"], horizontal=True)
    with wk_col2:
        asset_choice = st.radio("Product:", list(WEEKLY_ASSETS.keys()), horizontal=True)
    A = WEEKLY_ASSETS[asset_choice]
    _title_ph.markdown("<p style='color:" + MUTED + "; font-size:15px; margin-top:-10px;'>Showing <strong style='color:"
                       + TEXT + ";'>" + A["label"] + "</strong>: how the week traded, measured against the levels published before each open.</p>",
                       unsafe_allow_html=True)
    offset = 0 if week_choice == "This week" else 1
    try:
        today = pd.Timestamp.now(tz="US/Eastern").normalize()
    except Exception:
        today = pd.Timestamp.now().normalize()   # tzdata unavailable; fall back to naive time
    week_start = (today - pd.Timedelta(days=today.weekday())) - pd.Timedelta(weeks=offset)
    week_end = week_start + pd.Timedelta(days=4)
    # Is the selected week finished, and is today's session still open?
    try:
        now_et = pd.Timestamp.now(tz="US/Eastern")
    except Exception:
        now_et = pd.Timestamp.now()
    today_date = now_et.normalize().date()
    week_complete = today_date > week_end.date()
    session_open = (today_date <= week_end.date() and today_date >= week_start.date()
                    and now_et.weekday() < 5 and 9 <= now_et.hour < 16)

    range_txt = "Week of " + week_start.strftime("%b %d") + " – " + week_end.strftime("%b %d, %Y")
    if week_complete:
        st.markdown("<div style='background:" + PANEL + "; border:1px solid " + LINE + "; border-left:3px solid " + GREEN
                    + "; border-radius:0 8px 8px 0; padding:11px 15px; margin-bottom:6px;'>"
                    "<span style='font-size:13.5px; color:#cdd8e4;'><strong>" + range_txt + ": complete.</strong> "
                    "All five sessions are settled; nothing below will change.</span></div>", unsafe_allow_html=True)
    else:
        done = [d.strftime("%a") for d in pd.date_range(week_start, min(now_et.normalize(), week_end)) if d.weekday() < 5]
        partial = ""
        if session_open and done:
            partial = (" <strong>" + done[-1] + " is still trading</strong>, so today's column, the price profile "
                       "and the movers all move with the tape.")
        elif done:
            partial = " " + done[-1] + " has settled; the rest of the week is still to come."
        st.markdown("<div style='background:" + PANEL + "; border:1px solid " + LINE + "; border-left:3px solid " + AMBER
                    + "; border-radius:0 8px 8px 0; padding:11px 15px; margin-bottom:6px;'>"
                    "<span style='font-size:13.5px; color:#cdd8e4;'><strong>Week to date: " + range_txt + ".</strong> "
                    "Every section below covers Monday's open through the latest print, not a finished week."
                    + partial + " Publish from the completed week for final numbers.</span></div>",
                    unsafe_allow_html=True)
    st.caption("Generated automatically from the published levels and market data · prices refresh every 15 minutes")

    @st.cache_data(ttl=900)
    def get_week_bars(ticker, start_str, end_str):
        h = fetch_history(ticker, start=start_str, end=end_str, interval="5m")
        if h.empty:
            return None
        try:
            h.index = h.index.tz_convert("US/Eastern")
        except (TypeError, AttributeError):
            pass
        return trim_spikes(h)

    def trim_spikes(h):
        """Cut back a wick that is a bad print, not trading: longer than ten typical 5-minute bars AND more than
        1% of price beyond the bar's body. A real news spike rarely clears both; a stray tick (a 160-point ES wick on a
        bar whose body sits 150 points away) does, and it would otherwise fake sweeps of every level in between."""
        if h is None or len(h) < 20:
            return h
        h = h.copy()
        rng_ = (h["High"] - h["Low"]).median()
        top_, bot_ = h[["Open", "Close"]].max(axis=1), h[["Open", "Close"]].min(axis=1)
        lim = np.maximum(10.0 * rng_, 0.01 * top_)
        h["High"] = np.where(h["High"] - top_ > lim, top_, h["High"])
        h["Low"] = np.where(bot_ - h["Low"] > lim, bot_, h["Low"])
        return h

    @st.cache_data(ttl=1800)
    def get_week_change(tickers, start_str, end_str):
        # One batched request for the whole list instead of one call per ticker
        return fetch_many_changes(list(tickers), start_str, end_str)

    s_str = week_start.strftime("%Y-%m-%d")
    e_str = (week_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        bars = get_week_bars(A["yf"], s_str, e_str)
    except Exception as e:
        bars = None
        if "RateLimit" in type(e).__name__ or "rate" in str(e).lower():
            st.warning("Yahoo Finance is rate-limiting requests right now. Wait a minute and reload. "
                       "The data is cached for 15 minutes once it loads.")
        else:
            st.warning("Market data could not be loaded right now. Wait a moment and reload.")
        st.stop()
    peer_daily = get_week_change([A["peer"]], s_str, e_str)

    if bars is None or bars.empty:
        st.info("Market data for this week isn't available yet. Intraday history is limited to roughly the last 60 days.")
        st.stop()

    daily = bars.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    daily = daily[daily.index.dayofweek < 5]

    # ---------- Verdict tiles ----------
    wk_open, wk_close = float(daily["Open"].iloc[0]), float(daily["Close"].iloc[-1])
    wk_pct = (wk_close / wk_open - 1.0) * 100.0
    wk_range = float(daily["High"].max() - daily["Low"].min())

    tiles = tile(A["label"] + " On The Week", "{:+.1f}%".format(wk_pct),
                 "{:,.0f} → {:,.0f}".format(wk_open, wk_close), GREEN if wk_pct >= 0 else RED)
    if A["peer"] in peer_daily:
        peer_pct = peer_daily[A["peer"]]
        tiles += tile(A["peer_label"] + " On The Week", "{:+.1f}%".format(peer_pct),
                      "led " + A["label"] if abs(peer_pct) > abs(wk_pct) else "lagged " + A["label"],
                      GREEN if peer_pct >= 0 else RED)
    tiles += tile("Weekly Range", "{:,.0f} pts".format(wk_range),
                  "{:,.0f} low → {:,.0f} high".format(float(daily["Low"].min()), float(daily["High"].max())))

    # ---------- 1. Level Report Card (auto-graded) ----------
    show_untested = operator and st.checkbox("Show levels that were never tested this week", value=False,
                                help="Off by default so the card stays readable. Levels price never reached are hidden.")
    def grade_level(published_sup, bottom, top, d_open, d_high, d_low, d_close):
        """Grade one published zone against one session, by the role it actually had.

        SPX levels are published Sunday off Friday's cash close, so a Monday gap can
        invert a level before the cash open. A zone below the open acts as support and
        a zone above it acts as resistance, whatever it was labelled on Sunday. Grading
        by the effective role keeps the level in play instead of scoring a false break.

        Returns (grade, effective_sup, flipped).
        """
        if d_open >= top:
            eff = True          # price opened above the zone: it is support today
        elif d_open <= bottom:
            eff = False         # price opened below the zone: it is resistance today
        else:
            eff = published_sup  # opened inside the zone; keep the published role
        flipped = (eff != published_sup)

        if eff:
            if d_low > top:
                g = "none"
            elif d_close < bottom:
                g = "break"
            elif d_low < bottom and d_close >= bottom:
                g = "both"
            else:
                g = "hold"
        else:
            if d_high < bottom:
                g = "none"
            elif d_close > top:
                g = "break"
            elif d_high > top and d_close <= top:
                g = "both"
            else:
                g = "hold"
        return g, eff, flipped

    try:
        lv = pd.read_csv(SHEET_URL)
        lv = lv[lv["Ticker"].astype(str).str.strip() == A["sheet"]]
        if "Date" in lv.columns:
            lv["_dt"] = parse_date_col(lv["Date"]).dt.normalize()
    except Exception:
        lv = pd.DataFrame()

    card_html, tested, held = "", 0, 0
    ma_tested = ma_held = st_tested = st_held = flips = 0
    setups = []
    has_dates = (not lv.empty) and ("_dt" in lv.columns) and lv["_dt"].notna().any()
    n_rows_all = 0
    graded_rows = []

    if not lv.empty:
        raw = []
        for _, r in lv.iterrows():
            try:
                b, t = float(r["Bottom"]), float(r["Top"])
            except Exception:
                continue
            if b > t:
                b, t = t, b
            raw.append(dict(sup=str(r["Type"]).strip().lower() == "support", b=b, t=t,
                            lbl=clean_str(r.get("Label")),
                            d=(r["_dt"].date() if (has_dates and pd.notna(r.get("_dt"))) else None)))

        # A level that drifts a point or two day to day is ONE level, not several.
        # Cluster overlapping (or nearly touching) zones on the same side into one row.
        # Group by side AND label first: the 8MA and the 21MA are different levels
        # even when their ranges happen to overlap on different days of the week.
        groups = {}
        for x in raw:
            groups.setdefault((x["sup"], x["lbl"].strip().upper()), []).append(x)

        clusters = []
        for (side, _lblkey), grp in groups.items():
            items = sorted(grp, key=lambda x: (x["b"] + x["t"]) / 2.0)
            cur = None
            for it in items:
                tol = max(3.0, ((it["b"] + it["t"]) / 2.0) * 0.0004)
                if cur is not None and it["b"] <= cur["t"] + tol:
                    cur["b"] = min(cur["b"], it["b"])
                    cur["t"] = max(cur["t"], it["t"])
                    cur["members"].append(it)
                else:
                    if cur is not None:
                        clusters.append(cur)
                    cur = dict(sup=side, b=it["b"], t=it["t"], members=[it])
            if cur is not None:
                clusters.append(cur)
        clusters.sort(key=lambda c: -c["t"])
        n_rows_all = len(clusters)

        style_map = {"hold": ("rgba(38,166,154,.22)", GREEN, "HELD"), "break": ("rgba(239,83,80,.22)", RED, "BRK"),
                     "both": ("rgba(240,185,11,.30)", AMBER, "LBAF"), "none": ("#141a24", "#3d4757", "-"),
                     "unpub": ("transparent", "#2b3444", "\u00b7")}

        # Grade every cluster first, then decide which rows are worth showing
        graded_rows = []
        for c in clusters:
            labels_seen = [m["lbl"] for m in c["members"] if m["lbl"]]
            lbl = max(set(labels_seen), key=labels_seen.count) if labels_seen else ""
            is_ma = lbl.upper().endswith("MA")
            cells, any_test = [], False
            for _, d in daily.iterrows():
                dt = d.name.date()
                if has_dates:
                    todays = [m for m in c["members"] if m["d"] == dt]
                else:
                    todays = c["members"]
                if not todays:
                    cells.append("unpub")
                    continue
                zb = min(m["b"] for m in todays)
                zt = max(m["t"] for m in todays)
                g, eff_sup, flipped = grade_level(c["sup"], zb, zt, float(d["Open"]), float(d["High"]),
                                                  float(d["Low"]), float(d["Close"]))
                cells.append((g, eff_sup, flipped))
                if g == "both":
                    # This is the look-below-and-fail / look-above-and-fail setup.
                    d_low, d_high, d_close = float(d["Low"]), float(d["High"]), float(d["Close"])
                    extreme = d_low if eff_sup else d_high
                    # Entry is the reclaim, not the sweep extreme. For a zone, the near edge: the bottom of a
                    # support zone, the top of a resistance zone.
                    day_bars = bars[bars.index.date == d.name.date()]
                    rc = find_reclaim(day_bars, zb if eff_sup else zt, eff_sup)
                    pts = None
                    if rc is not None:
                        pts = (d_close - rc["price"]) if eff_sup else (rc["price"] - d_close)
                    setups.append(dict(day=d.name, zone=(zb, zt), sup=eff_sup, lbl=lbl, extreme=extreme,
                                       reclaim=rc, close=d_close, pts=pts, flipped=flipped,
                                       kind="LBAF" if eff_sup else "LAAF", t1=None, t1_hit=None))
                if g != "none":
                    any_test = True
                    tested += 1
                    if flipped:
                        flips += 1
                    if is_ma:
                        ma_tested += 1
                    else:
                        st_tested += 1
                    if g == "hold":
                        held += 1
                        if is_ma:
                            ma_held += 1
                        else:
                            st_held += 1
            graded_rows.append(dict(sup=c["sup"], b=c["b"], t=c["t"], lbl=lbl, cells=cells, tested=any_test))

        # Only levels published for the sessions shown belong on this card. A level from another week is not
        # "untested" here; it simply was not part of this week.
        graded_rows = [r for r in graded_rows if any(not (isinstance(c_, str) and c_ == "unpub") for c_ in r["cells"])]
        shown = graded_rows if show_untested else [r for r in graded_rows if r["tested"]]
        if not shown:
            shown = graded_rows

        head = "<tr><th style='text-align:left; width:230px;'>Published Level</th>"
        for d in daily.index:
            is_live = session_open and d.date() == today_date
            head += ("<th>" + d.strftime("%a")
                     + ("<div style='color:" + AMBER + "; font-size:9.5px; letter-spacing:0.4px; font-weight:600;'>LIVE</div>"
                        if is_live else "")
                     + "</th>")
        head += "</tr>"

        body = ""
        for r in shown:
            dot = GREEN if r["sup"] else RED
            row = ("<td class='lv'><span style='display:inline-block;width:8px;height:8px;border-radius:50%;background:"
                   + dot + ";margin-right:7px;'></span>" + level_name(r["sup"], r["b"], r["t"], r["lbl"]) + "</td>")
            for cell in r["cells"]:
                if isinstance(cell, tuple):
                    g, eff_sup, flipped = cell
                else:
                    g, eff_sup, flipped = cell, r["sup"], False
                bgc, fgc, txt = style_map[g]
                if g == "hold":
                    txt = "HELD" if eff_sup else "REJ"
                elif g == "both":
                    txt = "LBAF" if eff_sup else "LAAF"
                if flipped and g in ("hold", "break", "both"):
                    txt += "*"
                row += ("<td><span style='display:block;height:32px;line-height:32px;border-radius:5px;background:" + bgc
                        + ";color:" + fgc + ";font-family:IBM Plex Mono,monospace;font-size:14px;font-weight:600;'>" + txt + "</span></td>")
            body += "<tr>" + row + "</tr>"

        card_html = "" if not shown else ("<style>.rc{width:100%;border-collapse:collapse}"
                     ".rc th{font-size:12.5px;text-transform:uppercase;letter-spacing:0.7px;color:" + MUTED
                     + ";padding:0 0 11px;font-weight:600;text-align:center}"
                     ".rc td{padding:5px 4px;text-align:center}"
                     ".rc td.lv{text-align:left;font-family:'IBM Plex Mono',monospace;font-size:15px;"
                     "white-space:nowrap;color:" + TEXT + "}"
                     "</style><table class='rc'>" + head + body + "</table>")

    n_rev = len(setups)          # look below / above and fails: these count toward "levels worked"

    # ---- Hold and Press setups from the plan (Setups tab) ----
    # A hold or press below X is a short: price trades at or above X (the open counts), then a 5-minute bar closes
    # below X, and that close is the entry. Above X is the mirror image, a long. Points run to the day's close, and
    # T1 is the plan's first target, hit if price reaches it after the entry bar. A plan line that never triggers is
    # listed as not triggered, so the plan is graded as well as the tape.
    try:
        ps = pd.read_csv(SETUPS_SHEET_URL)
        ps = ps[ps["Ticker"].astype(str).str.strip() == A["sheet"]].copy()
        ps["_dt"] = parse_date_col(ps["Date"]).dt.normalize()
    except Exception:
        ps = pd.DataFrame()
    not_triggered = []
    if not ps.empty:
        day_of = {d_.name.date(): d_ for _, d_ in daily.iterrows()}
        for _, pr in ps.iterrows():
            if pd.isna(pr["_dt"]) or pr["_dt"].date() not in day_of:
                continue
            try:
                X = float(pr["Level"])
            except Exception:
                continue
            kind_ = str(pr["Kind"]).strip().upper()
            is_long = str(pr["Side"]).strip().lower().startswith("l")
            dd = day_of[pr["_dt"].date()]
            dname = dd.name.strftime("%a")
            live_day = session_open and dd.name.date() == today_date
            tg_ = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(pr.get("Targets", "")))] if pd.notna(pr.get("Targets")) else []
            if kind_ in ("LBAF", "LAAF"):
                # planned reversal: did the detector find one at this level that day?
                if not any(s_["kind"] == kind_ and s_["day"] == dd.name and s_["zone"][0] - 3 <= X <= s_["zone"][1] + 3
                           for s_ in setups):
                    not_triggered.append(dname + " " + ("look below and fail of " if kind_ == "LBAF" else "look above and fail of ")
                                         + "{:.0f}".format(X) + (" (not yet)" if live_day else ""))
                continue
            if kind_ not in ("HOLD", "PRESS"):
                continue
            day_bars = bars[bars.index.date == dd.name.date()]
            armed, ent = False, None
            for j_, (ts_, b_) in enumerate(day_bars.iterrows()):
                if not armed and ((float(b_["Low"]) <= X) if is_long else (float(b_["High"]) >= X)):
                    armed = True
                if armed and ((float(b_["Close"]) > X) if is_long else (float(b_["Close"]) < X)):
                    ent = (j_, ts_, float(b_["Close"]))
                    break
            word = ("Hold " if kind_ == "HOLD" else "Press ") + ("above " if is_long else "below ")
            if ent is None:
                why_ = ("not yet" if live_day else
                        ("price never got back to it" if not armed else "price never closed " + ("above" if is_long else "below") + " it"))
                not_triggered.append(dname + " " + word.lower() + "{:.0f}".format(X) + " (" + why_ + ")")
                continue
            d_close = float(dd["Close"])
            pts = (d_close - ent[2]) if is_long else (ent[2] - d_close)
            after = day_bars.iloc[ent[0] + 1:]
            t1 = tg_[0] if tg_ else None
            t1_hit = None
            if t1 is not None:
                t1_hit = bool(len(after)) and bool((after["High"] >= t1).any() if is_long else (after["Low"] <= t1).any())
            setups.append(dict(day=dd.name, zone=(X, X), sup=is_long, lbl="", extreme=None,
                               reclaim=dict(price=ent[2], ts=ent[1]), close=d_close, pts=pts, flipped=False,
                               kind=("Hold" if kind_ == "HOLD" else "Press"), t1=t1, t1_hit=t1_hit))

    # A Hold is the fallback for a day when price never pulls back (or rallies) into the reversal setup. Once a look below
    # and fail has fired, a later hold above that day is not taken, and the same for a look above and fail and a hold
    # below. A hold that fired first stands, and Press setups are never affected.
    _kept = []
    for s_ in setups:
        if s_["kind"] == "Hold" and s_["reclaim"] is not None:
            rev = "LBAF" if s_["sup"] else "LAAF"
            first = [r_ for r_ in setups if r_["kind"] == rev and r_["day"] == s_["day"] and r_["reclaim"] is not None
                     and r_["reclaim"]["ts"] < s_["reclaim"]["ts"]]
            if first:
                not_triggered.append(s_["day"].strftime("%a") + " hold " + ("above " if s_["sup"] else "below ")
                                     + "{:.0f}".format(s_["zone"][0]) + " (a look " + ("below" if s_["sup"] else "above")
                                     + " and fail fired first)")
                continue
        _kept.append(s_)
    setups = _kept

    # Stacked levels swept by one move are one trade, not four: merge rows that share the day, the side and the
    # reclaim bar (or, with no reclaim, the sweep extreme), listing every level the move ran through.
    _grp = {}
    for s_ in setups:
        k_ = (s_["day"], s_["kind"], s_["sup"],
              (s_["reclaim"]["ts"] if s_["reclaim"] is not None else ("x", round(s_["extreme"] or 0.0, 2))))
        if k_ in _grp:
            _grp[k_]["levels"].append(s_)
        else:
            _grp[k_] = dict(s_, levels=[s_])
    moves = list(_grp.values())

    # One tile for the week's setups: how many fired, how many closed the day in profit and the net points. The level
    # by level grading (held, rejected, broke) stays in the operator's graded grid below.
    if moves:
        _pp_t = [m_["pts"] for m_ in moves if m_["pts"] is not None]
        _won_t = sum(1 for v in _pp_t if v > 0)
        tiles += tile("Setups", "%d of %d in profit" % (_won_t, len(moves)),
                      "{:+.0f} pts net · fails, holds and presses".format(sum(_pp_t)),
                      GREEN if sum(_pp_t) > 0 else RED)
    elif tested or graded_rows:
        tiles += tile("Setups", "none yet", "no plan setup has fired this week", MUTED)
    st.markdown("<div class='ns-row'>" + tiles + "</div>", unsafe_allow_html=True)
    map_ph = st.container()     # "The map for next week" is filled in below, once the levels and time at price are known
    st.divider()

    # ---------- 1. Setups that fired (the proof), then every level graded, folded away ----------
    if moves:
        # oldest first: by day, then by the time the entry filled
        moves.sort(key=lambda m_: (m_["day"], m_["reclaim"]["ts"] if m_["reclaim"] is not None else m_["day"]))
        rows_html = ""
        for m_ in moves:
            kind = {"LBAF": "Look below and fail", "LAAF": "Look above and fail",
                    "Hold": "Hold " + ("above" if m_["sup"] else "below"),
                    "Press": "Press " + ("above" if m_["sup"] else "below")}[m_["kind"]]
            if m_.get("t1") is not None:
                kind += ("<div style='font-size:11px;font-weight:400;color:" + (GREEN if m_["t1_hit"] else MUTED) + ";'>T1 "
                         + "{:.0f}".format(m_["t1"]) + (" hit" if m_["t1_hit"] else " not reached") + "</div>")
            names = []
            for s_ in sorted(m_["levels"], key=lambda z: -z["zone"][1]):
                zb, zt = s_["zone"]
                nm = ("{:.0f}".format(zb) if abs(zt - zb) < 0.5 else "{:.0f} to {:.0f}".format(zb, zt))
                names.append(nm + (" (" + s_["lbl"] + ")" if s_["lbl"] else "") + ("*" if s_["flipped"] else ""))
            if m_["reclaim"] is not None:
                rc_txt = "{:.0f}".format(m_["reclaim"]["price"])
                # the bar's close, when the entry fills, in Eastern time
                tm_txt = (m_["reclaim"]["ts"] + pd.Timedelta(minutes=5)).strftime("%H:%M")
            else:
                rc_txt = tm_txt = "-"
            rows_html += ("<tr><td style='color:" + MUTED + ";'>" + m_["day"].strftime("%a") + "</td>"
                          "<td style='font-weight:600;'>" + tm_txt + "</td>"
                          "<td style='font-weight:600;color:" + (GREEN if m_["sup"] else RED) + ";'>" + kind + "</td>"
                          "<td>" + ", ".join(names) + "</td>"
                          "<td style='text-align:right;color:" + MUTED + ";'>" + ("{:.0f}".format(m_["extreme"]) if m_["extreme"] is not None else "-") + "</td>"
                          "<td style='text-align:right;'>" + rc_txt + "</td>"
                          "<td style='text-align:right;'>" + "{:.0f}".format(m_["close"]) + "</td>"
                          "<td style='text-align:right;font-weight:700;color:"
                          + ((GREEN if m_["pts"] >= 0 else RED) if m_["pts"] is not None else MUTED) + ";'>"
                          + (("{:+.0f}".format(m_["pts"]) if abs(m_["pts"]) >= 0.5 else "0") if m_["pts"] is not None else "-") + "</td></tr>")
        _pp = [m_["pts"] for m_ in moves if m_["pts"] is not None]
        _won = sum(1 for v in _pp if v > 0)
        st.markdown("<div class='ns-section' style='margin-top:18px;'>🎯 Setups That Fired</div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "<strong style='color:" + TEXT + ";'>" + str(len(moves)) + " setup" + ("" if len(moves) == 1 else "s")
                    + ", " + str(_won) + " closed the day in profit, net " + "{:+.0f}".format(sum(_pp)) + " points.</strong> "
                    "Look below / above and fail: entry is the first 5-minute close back through the level after the sweep. "
                    "Hold and Press (from the plan): entry is the first 5-minute close through the level. Points run to the day's close; "
                    "levels taken out by the same move are one setup.</p>", unsafe_allow_html=True)
        st.markdown("<table class='ns-tbl'><tr>"
                    "<th style='text-align:left;'>Day</th><th style='text-align:left;'>Fired (ET)</th><th style='text-align:left;'>Setup</th>"
                    "<th style='text-align:left;'>Level</th><th style='text-align:right;'>Swept to</th>"
                    "<th style='text-align:right;'>Entry</th>"
                    "<th style='text-align:right;'>Close</th><th style='text-align:right;'>Points</th>"
                    "</tr>" + rows_html + "</table>", unsafe_allow_html=True)
    if not_triggered:
        st.markdown("<p style='color:" + MUTED + "; font-size:13px; margin:8px 2px 0 2px;'><strong>In the plan, not triggered:</strong> "
                    + "; ".join(not_triggered) + ".</p>", unsafe_allow_html=True)

    if not operator:
        pass                    # the graded grid and the sheet notices are for the operator only
    elif lv.empty:
        st.markdown("<div style='border:1px dashed #444; border-radius:8px; padding:16px; color:" + MUTED + "; font-size:13.5px;'>"
                    "No published levels found for <strong>" + A["sheet"] + "</strong> in the levels sheet. "
                    "Add rows with that ticker and the report card will grade them automatically.</div>",
                    unsafe_allow_html=True)
    elif not card_html:
        st.markdown("<div style='border:1px dashed #444; border-radius:8px; padding:16px; color:" + MUTED + "; font-size:13.5px;'>"
                    "No levels were published for <strong>" + A["sheet"] + "</strong> on these sessions, so there is nothing to "
                    "grade yet. Once that week's levels are in the sheet, the card grades them automatically.</div>",
                    unsafe_allow_html=True)
    else:
        with st.expander("📋 Every published level, graded" + ((": %d of %d worked" % (held + n_rev, tested)) if tested else ""),
                         expanded=False):
            st.markdown("<p class='ns-sub' style='color:" + MUTED + "; font-size:13.5px; margin:0 0 10px 2px;'>"
                        "<strong style='color:" + AMBER + ";'>LBAF</strong> / <strong style='color:" + AMBER + ";'>LAAF</strong> = "
                        "look below / above and fail · HELD = support held · REJ = resistance turned price away · BRK = closed "
                        "through · a dash = never reached. Graded by the role the level had at the open; an asterisk means a gap "
                        "flipped it.</p>", unsafe_allow_html=True)
            st.markdown("<div class='ns-panel'>" + card_html + "</div>", unsafe_allow_html=True)

    # ---------- 2. Where the week was fought (time at price) ----------
    # the map uses its most-traded price; the chart itself is operator only
    if operator:
        st.markdown("<div class='ns-section'>📊 Where The Week Was Fought</div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "Share of 5-minute closes by price bucket: the prices that actually mattered. Builds through the week as bars print.</p>", unsafe_allow_html=True)
    bucket = max(5, round(wk_range / 12.0 / 5.0) * 5)
    closes = bars["Close"].dropna()
    b_idx = (closes / bucket).round().astype(int)
    counts = b_idx.value_counts().sort_index(ascending=False)
    peak = int(counts.max()) if not counts.empty else 1
    tap = ""
    for k, c in counts.items():
        px_lvl = k * bucket
        w = c / peak * 84.0   # leave room so the tag never clips at the panel edge
        tag = ""
        if c == peak:
            tag = ("<span style='margin-left:10px;font-family:IBM Plex Mono,monospace;font-size:12.5px;padding:1px 8px;"
                   "border-radius:3px;background:rgba(41,98,255,.2);color:#7aa2ff;white-space:nowrap;'>most-traded price</span>")
        tap += ("<div style='display:flex;align-items:center;height:24px;margin-bottom:4px;'>"
                "<div style='width:80px;font-family:IBM Plex Mono,monospace;font-size:14px;color:" + MUTED
                + ";text-align:right;padding-right:12px;'>" + "{:,.0f}".format(px_lvl) + "</div>"
                "<div style='flex:1;display:flex;align-items:center;min-width:0;'>"
                "<div style='height:18px;border-radius:3px;flex:none;width:" + "{:.1f}".format(w)
                + "%;background:linear-gradient(90deg,#2b6f6a,#26a69a);'></div>" + tag + "</div></div>")
    if operator:
        st.markdown("<div class='ns-panel'>" + tap + "</div>", unsafe_allow_html=True)

    # ---------- The map for next week (rendered at the top, under the tiles) ----------
    # Three forward-looking lines built from what the week already showed: the 8 / 21 EMA regime, the published
    # levels nearest the close with what happened to them, and the week's most-traded price.
    @st.cache_data(ttl=1800)
    def get_daily_closes(ticker, end_str):
        h = fetch_history(ticker, period="1y", interval="1d")
        if h is None or not len(h):
            return None
        c = h["Close"].dropna()
        ix_ = pd.DatetimeIndex(c.index)
        if ix_.tz is not None:
            ix_ = ix_.tz_localize(None)
        c.index = ix_.normalize()
        return c[c.index < pd.Timestamp(end_str)]

    def _px(v):
        return "{:.0f}".format(v)       # whole numbers, no commas, as in the levels posts

    def _zone(b, t):
        return _px(b) if abs(t - b) < 1.0 else _px(b) + " to " + _px(t)

    map_rows = []
    # 1. regime
    try:
        dc = get_daily_closes(A["yf"], e_str)
        if dc is not None and session_open and len(dc) and dc.index[-1].date() == today_date:
            dc = dc.iloc[:-1]           # today's bar is unfinished: read the regime off the last settled close
    except Exception:
        dc = None

    def _regime(px_, e8v, e21v):
        if px_ < e21v:
            return "Bearish", RED
        return ("Bearish lean", AMBER) if px_ < e8v else ("Bullish", GREEN)
    if dc is not None and len(dc) >= 30:
        c_, e8_ = float(dc.iloc[-1]), float(dc.ewm(span=8, adjust=False).mean().iloc[-1])
        e21_ = float(dc.ewm(span=21, adjust=False).mean().iloc[-1])
        if c_ < e21_:
            reg, reg_col, reg_txt = "Bearish", RED, "closed below its 21 EMA"
        elif c_ < e8_:
            reg, reg_col, reg_txt = "Bearish lean", AMBER, "closed below its 8 EMA but above the 21"
        else:
            reg, reg_col, reg_txt = "Bullish", GREEN, "closed above its 8 EMA"
        _asof = dc.index[-1].strftime("%a")
        reg_line = ("<strong style='color:" + reg_col + ";'>" + reg + "</strong> at " + _asof + "'s close: " + A["label"] + " "
                    + reg_txt + " (" + _px(c_) + "; 8 EMA " + _px(e8_) + ", 21 EMA " + _px(e21_) + ").")
        # While a session is open the regime above is yesterday's. Say where today's price sits against the same averages,
        # so a big down (or up) day does not hide behind a stale label.
        if session_open and dc.index[-1].date() < today_date:
            live_reg, live_col = _regime(wk_close, e8_, e21_)
            pos = ("below both its 8 and 21 EMA" if wk_close < min(e8_, e21_) else
                   "above both its 8 and 21 EMA" if wk_close > max(e8_, e21_) else "between its 8 and 21 EMA")
            reg_line += (" <span style='color:" + live_col + ";'>Today so far " + A["label"] + " is " + _px(wk_close) + ", " + pos
                         + (": a close here makes it <strong>" + live_reg + "</strong>." if live_reg != reg else ".") + "</span>")
        map_rows.append(("Regime", reg_line))
    # 2. levels nearest the close, with what this week did to them
    if graded_rows:
        day_names = [d.strftime("%a") for d in daily.index]
        near = []
        for r in graded_rows:
            last = None
            for k_, cell in enumerate(r["cells"]):
                if isinstance(cell, tuple) and cell[0] in ("hold", "break", "both"):
                    last = (cell, day_names[k_])
            if r["b"] <= wk_close <= r["t"]:
                side_, dist = "inside", 0.0
            elif r["b"] > wk_close:
                side_, dist = "above", r["b"] - wk_close
            else:
                side_, dist = "below", wk_close - r["t"]
            if last is None:
                note = "not tested this week"
            else:
                (g_, eff_, _f), dn = last
                if g_ == "break":
                    note = ("support that broke " + dn) if eff_ else ("resistance that broke " + dn)
                elif g_ == "both":
                    note = ("look below and fail " + dn) if eff_ else ("look above and fail " + dn)
                else:
                    note = ("held " + dn) if eff_ else ("rejected price " + dn)
            near.append(dict(side=side_, dist=dist, key=_zone(r["b"], r["t"]), tested=last is not None,
                             name="<strong>" + _zone(r["b"], r["t"]) + "</strong>" + (" (" + r["lbl"] + ")" if r["lbl"] else ""),
                             note=note))
        # The same price can sit on the card twice (published with and without a label, or on different days).
        # Name it once, keeping the row that was actually tested.
        _best = {}
        for x in near:
            if x["key"] not in _best or (x["tested"] and not _best[x["key"]]["tested"]):
                _best[x["key"]] = x
        near = list(_best.values())
        for x in near:
            x["txt"] = x["name"] + ", " + x["note"]
        over = sorted([x for x in near if x["side"] == "above"], key=lambda x: x["dist"])[:2]
        under = sorted([x for x in near if x["side"] == "below"], key=lambda x: x["dist"])[:2]
        inside = [x for x in near if x["side"] == "inside"][:1]
        parts = []
        if inside:
            parts.append("Price closed inside " + inside[0]["name"] + " (" + inside[0]["note"] + ").")
        if over:
            parts.append("Overhead, now resistance: " + "; ".join(x["txt"] for x in over) + ".")
        if under:
            parts.append("Underneath, now support: " + "; ".join(x["txt"] for x in under) + ".")
        elif not inside:
            parts.append("No published support below the close: price is under every level posted this week.")
        if parts:
            map_rows.append(("Levels", " ".join(parts) + " <span style='color:" + MUTED + ";'>From this week's published "
                             "levels; the next levels post updates them.</span>"))
    # 3. the week's most-traded price
    if not counts.empty:
        poc = float(counts.idxmax() * bucket)
        gap = wk_close - poc
        if abs(gap) <= bucket:
            mag = ("Price closed at the week's most-traded price, <strong>" + _px(poc) + "</strong>: the market is in "
                   "balance there, so expect rotation around it until one side gives.")
        elif gap < 0:
            mag = ("The week's most-traded price, <strong>" + _px(poc) + "</strong>, is " + _px(-gap) + " points above the "
                   "close: the level buyers have to win back, and a magnet if they do.")
        else:
            mag = ("The week's most-traded price, <strong>" + _px(poc) + "</strong>, is " + _px(gap) + " points below the "
                   "close: the first place to look for support on a pullback.")
        map_rows.append(("Where it was fought", mag))
    if map_rows:
        rows_m = "".join("<div style='display:flex;gap:14px;padding:9px 0;border-top:" + ("none" if i_ == 0 else "1px solid #1c2434")
                         + ";'><div style='flex:none;width:150px;font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;"
                         "color:" + MUTED + ";font-weight:600;padding-top:3px;'>" + k_ + "</div><div style='font-size:14.5px;"
                         "color:" + TEXT + ";line-height:1.5;'>" + v_ + "</div></div>" for i_, (k_, v_) in enumerate(map_rows))
        with map_ph:
            st.markdown("<div class='ns-section' style='margin-top:16px;'>🧭 "
                        + ("The Map For Next Week" if week_complete else "The Map From Here")
                        + "</div><div class='ns-panel' style='border-left:3px solid " + BLUE + ";'>" + rows_m + "</div>"
                        + ("" if week_complete else "<p style='color:" + MUTED + ";font-size:12.5px;margin:2px 2px 0 2px;'>"
                           "The week is still in progress, so this map moves with it.</p>"), unsafe_allow_html=True)

    # ---------- 3. When the money moved ----------
    if operator:
        st.markdown("<div class='ns-section'>🕐 When The Money Moved</div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "Net points by session block: where the week's trend actually got made.</p>", unsafe_allow_html=True)
        blocks = [("Open → 11a", 9, 11), ("Midday", 11, 14), ("2p → Close", 14, 16)]
        if A["futures"]:
            blocks = [("Overnight", 4, 9)] + blocks   # Globex into the RTH open
        days = list(daily.index)
        hm = "<div style='display:grid;grid-template-columns:118px repeat(" + str(len(days)) + ",1fr);gap:6px;'>"
        hm += "<div></div>"
        for d in days:
            _live = session_open and d.date() == today_date
            hm += ("<div style='font-size:12.5px;text-transform:uppercase;letter-spacing:0.7px;color:"
                   + (AMBER if _live else MUTED)
                   + ";text-align:center;font-weight:600;'>" + d.strftime("%a")
                   + (" &bull; LIVE" if _live else "") + "</div>")
        cell_vals = {}
        for bname, h0, h1 in blocks:
            for d in days:
                seg = bars[(bars.index.date == d.date()) & (bars.index.hour >= h0) & (bars.index.hour < h1)]
                cell_vals[(bname, d)] = (float(seg["Close"].iloc[-1] - seg["Open"].iloc[0]) if len(seg) else None)
        mx = max([abs(v) for v in cell_vals.values() if v is not None] or [1.0])
        for bname, _, _ in blocks:
            hm += ("<div style='font-size:13.5px;color:" + MUTED + ";display:flex;align-items:center;justify-content:flex-end;"
                   "padding-right:10px;'>" + bname + "</div>")
            for d in days:
                v = cell_vals[(bname, d)]
                if v is None:
                    bgc, fgc, txt = "#141a24", "#3d4757", "-"
                else:
                    inten = min(0.62, 0.10 + abs(v) / mx * 0.52)
                    bgc = ("rgba(38,166,154,%.2f)" % inten) if v >= 0 else ("rgba(239,83,80,%.2f)" % inten)
                    fgc = GREEN if v >= 0 else RED
                    txt = "{:+.0f}".format(v)
                hm += ("<div style='height:44px;border-radius:6px;display:flex;align-items:center;justify-content:center;"
                       "background:" + bgc + ";color:" + fgc + ";font-family:IBM Plex Mono,monospace;font-size:15px;font-weight:600;'>"
                       + txt + "</div>")
        hm += "</div>"
        st.markdown("<div class='ns-panel'>" + hm + "</div>", unsafe_allow_html=True)

    # ---------- 4. Sector rotation ----------
    sec_chg = get_week_change(list(SECTORS.keys()), s_str, e_str)
    if False and sec_chg and not operator:      # readers: hidden (not actionable); flip False to show a one-line summary
        _srt = sorted(sec_chg.items(), key=lambda kv: -kv[1])
        _fmt = lambda kv: SECTORS.get(kv[0], kv[0]) + " <span style='color:" + (GREEN if kv[1] >= 0 else RED) + ";'>" + "{:+.1f}%".format(kv[1]) + "</span>"
        st.markdown("<div class='ns-panel' style='font-size:14px;'>🔄 <strong>Sectors:</strong> strongest "
                    + ", ".join(_fmt(kv) for kv in _srt[:2]) + "; weakest " + ", ".join(_fmt(kv) for kv in _srt[::-1][:2])
                    + ".</div>", unsafe_allow_html=True)
    if sec_chg and operator:
        st.markdown("<div class='ns-section'>🔄 Sector Rotation</div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "Move from Monday\u2019s open to the latest print for the selected week.</p>", unsafe_allow_html=True)
        smax = max([abs(v) for v in sec_chg.values()] or [1.0])
        rows = sorted(sec_chg.items(), key=lambda kv: -kv[1])
        srow = ""
        for tk, v in rows:
            w = abs(v) / smax * 46.0
            col = GREEN if v >= 0 else RED
            bar = ("<div style='position:absolute;left:50%;width:" + "{:.1f}".format(w) + "%;height:15px;background:" + col + ";border-radius:0 3px 3px 0;'></div>"
                   if v >= 0 else
                   "<div style='position:absolute;right:50%;width:" + "{:.1f}".format(w) + "%;height:15px;background:" + col + ";border-radius:3px 0 0 3px;'></div>")
            lab = ("<div style='position:absolute;left:calc(50% + " + "{:.1f}".format(w) + "% + 8px);font-family:IBM Plex Mono,monospace;font-size:13.5px;color:" + col + ";line-height:15px;'>" + "{:+.1f}%".format(v) + "</div>"
                   if v >= 0 else
                   "<div style='position:absolute;right:calc(50% + " + "{:.1f}".format(w) + "% + 8px);font-family:IBM Plex Mono,monospace;font-size:13.5px;color:" + col + ";line-height:15px;'>" + "{:+.1f}%".format(v) + "</div>")
            srow += ("<div style='display:flex;align-items:center;height:27px;'>"
                     "<div style='width:124px;font-size:14px;color:" + TEXT + ";'>" + SECTORS.get(tk, tk) + "</div>"
                     "<div style='flex:1;position:relative;height:15px;'>"
                     "<div style='position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:#2c3648;'></div>"
                     + bar + lab + "</div></div>")
        st.markdown("<div class='ns-panel'>" + srow + "</div>", unsafe_allow_html=True)

    # ---------- 5. Leaders and laggards ----------
    if operator:        # readers meet the leaders in the watchlist below, where they come with an entry level
        st.markdown("<div class='ns-section'>🏆 Biggest Movers On The Week</div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "Ranked by size of move, Monday\u2019s open to the latest print. The board reshuffles as the week goes on.</p>", unsafe_allow_html=True)
    mv = get_week_change(WATCHLIST, s_str, e_str)

    # One download of daily bars feeds both the trend chips on this board and the watchlist below,
    # instead of fetching the same 34 tickers twice.
    @st.cache_data(ttl=1800)
    def get_watch_ohlc(tickers, start_str):
        return fetch_many_ohlc(list(tickers), start_str, adjusted=True)

    _wstart = (pd.Timestamp(e_str) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    try:
        wo = get_watch_ohlc(tuple(WATCHLIST), _wstart)
    except Exception:
        wo = {}
    # The chips describe the selected week, so they use closes only up to that week's end (the end date is
    # exclusive, as it was when this was a separate download). The watchlist below uses the latest data.
    _hist_end = pd.Timestamp(e_str)
    hist = (pd.DataFrame({t_: d_["Close"].loc[d_.index < _hist_end] for t_, d_ in wo.items()}) if wo else None)

    def trend_character(tkr):
        """Where a name sits against its own moving averages, and how stretched it is.

        A weekly percentage says nothing about whether a name is a good entry. The
        labels below are directional: a name in a clean downtrend is a different
        proposition from one that has already fallen 15% below its 21MA, just as a
        continuation long differs from a name that is badly extended. Returns
        (label, colour, extension %) or None.
        """
        if hist is None or tkr not in hist.columns:
            return None
        s = hist[tkr].dropna()
        if len(s) < 60:
            return None
        e8 = s.ewm(span=8, adjust=False).mean()
        e21 = s.ewm(span=21, adjust=False).mean()
        s50 = s.rolling(50).mean()
        px = float(s.iloc[-1])
        ext = (px / float(e21.iloc[-1]) - 1.0) * 100.0

        above8 = px > float(e8.iloc[-1])
        above21 = px > float(e21.iloc[-1])
        above50 = pd.notna(s50.iloc[-1]) and px > float(s50.iloc[-1])
        was_below21 = bool((s.iloc[-6:-1] < e21.iloc[-6:-1]).any())
        was_above21 = bool((s.iloc[-6:-1] > e21.iloc[-6:-1]).any())

        # ---- uptrend: above all three ----
        if above8 and above21 and above50:
            if was_below21:
                return ("Reclaim", BLUE, ext)
            if ext >= 12.0:
                return ("Very extended", RED, ext)
            if ext >= 8.0:
                return ("Extended", AMBER, ext)
            return ("Continuation", GREEN, ext)

        # ---- downtrend: below all three ----
        if (not above8) and (not above21) and (not above50):
            if was_above21:
                return ("Fresh breakdown", RED, ext)
            if ext <= -12.0:
                return ("Very extended down", BLUE, ext)
            if ext <= -8.0:
                return ("Extended down", AMBER, ext)
            return ("Downtrend", RED, ext)

        # ---- in between ----
        if (not above50) and above21:
            return ("Bouncing", AMBER, ext)      # counter-trend rally inside a downtrend
        if above50 and not above21:
            return ("Losing the 21MA", AMBER, ext)
        return ("Mixed", MUTED, ext)
    if mv:
        ranked = sorted(mv.items(), key=lambda kv: -kv[1])
        leaders, laggards = ranked[:6], ranked[-6:][::-1]

        def mover_panel(title, items, color):
            h = ("<div class='ns-panel'><div style='font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;color:"
                 + MUTED + ";font-weight:600;margin-bottom:10px;'>" + title + "</div>")
            for tk, v in items:
                ch = trend_character(tk)
                chip = ""
                if ch is not None:
                    lab, ccol, ext = ch
                    chip = ("<span style='border:1px solid " + ccol + ";color:" + ccol + ";font-size:10.5px;"
                            "font-weight:600;padding:1px 7px;border-radius:4px;margin-left:10px;'>" + lab + "</span>"
                            "<span style='color:" + MUTED + ";font-family:IBM Plex Mono,monospace;font-size:11.5px;"
                            "margin-left:8px;'>" + "{:+.1f}% vs 21MA".format(ext) + "</span>")
                h += ("<div style='display:flex;align-items:center;background:" + PANEL2 + ";border:1px solid " + LINE
                      + ";border-radius:6px;padding:9px 13px;margin-bottom:6px;'>"
                      "<span style='font-family:Space Grotesk,sans-serif;font-weight:700;font-size:14px;'>" + tk + "</span>"
                      + chip +
                      "<span style='margin-left:auto;font-family:IBM Plex Mono,monospace;font-size:14px;font-weight:600;color:"
                      + (GREEN if v >= 0 else RED) + ";'>" + "{:+.1f}%".format(v) + "</span></div>")
            return h + "</div>"

        if operator:
            mc1, mc2 = st.columns(2)
            with mc1:
                st.markdown(mover_panel("Leaders", leaders, GREEN), unsafe_allow_html=True)
            with mc2:
                st.markdown(mover_panel("Laggards", laggards, RED), unsafe_allow_html=True)

    # ---------- 6. Pullback watchlist ----------
    @st.cache_data(ttl=1800)
    def get_spx_daily(start_str):
        h = fetch_history("^SPX", start=start_str, interval="1d")
        return h[["Open", "Close"]].dropna() if (h is not None and len(h)) else None

    def _settled(df):
        """Drop today's bar while the session is open, so the levels below do not move with the tape."""
        if df is not None and len(df) and session_open and df.index[-1].date() == today_date:
            return df.iloc[:-1]
        return df

    st.markdown("<div class='ns-section'>🎯 Pullback Watchlist</div>", unsafe_allow_html=True)
    st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                "The biggest gainers of the last five sessions that can still set up at the screener's 2:1 (the same list "
                "the Discord swing alerts watch). Set a price alert at "
                "<strong>Becomes a candidate at</strong>; when price gets there and closes back through, check the Swing Screener "
                "page (it runs the full rules) and the earnings date. <strong>From here</strong> is the move needed to get there, "
                "<strong>Room to T1</strong> the distance from there to the first target. The 21MA moves daily, so these levels do too.</p>", unsafe_allow_html=True)

    # The watchlist ranks the last five settled sessions, not the calendar week, so it means as much on a Tuesday as
    # on a Friday. The Discord swing alerts use the same ranking (swing_alerts.py, week_leaders).
    _chg5 = {}
    for _t, _d in (wo or {}).items():
        _c5 = _settled(_d)["Close"].dropna() if _d is not None else None
        if _c5 is not None and len(_c5) >= 6:
            _chg5[_t] = (float(_c5.iloc[-1]) / float(_c5.iloc[-6]) - 1.0) * 100.0
    _r5 = sorted(_chg5.items(), key=lambda kv: -kv[1])
    # a name that is down over the five sessions is not strong, only less weak: leaders must be up
    leaders, laggards = [kv for kv in _r5 if kv[1] > 0][:6], _r5[-6:][::-1]
    if not _chg5:
        st.info("Price history for the watchlist is not available right now.")
    else:
        wl_spx3 = None          # the index's three-month return, which the screener's relative-strength rule needs
        try:
            sp_ = get_spx_daily(_wstart)
            if sp_ is not None:
                sp_ = _settled(sp_)
                if len(sp_) > 65:
                    wl_spx3 = (float(sp_["Close"].iloc[-1]) / float(sp_["Close"].iloc[-64]) - 1.0) * 100.0
        except Exception:
            wl_spx3 = None

        def _wl_rows(items, is_long):
            out = []
            for tkr, wkpct in items:
                if tkr not in wo:
                    continue
                s_ = watch_state(_settled(wo[tkr]), is_long)
                if s_:
                    if s_["state"] == "now" and wl_spx3 is not None:   # in range by price: does the full rule set agree?
                        why_ = []
                        try:
                            ok_ = screen_setup(tkr, _settled(wo[tkr]), is_long, SCREEN_DEFAULTS, wl_spx3, why_)
                        except Exception:       # a price frame problem must never take the page down
                            ok_, why_ = None, ["could not be checked right now"]
                        s_["on_screener"], s_["screen_why"] = ok_ is not None, (why_[0] if why_ else "")
                    out.append((tkr, wkpct, s_))
            out.sort(key=lambda r: (0 if r[2]["state"] == "now" else (3 if r[2]["state"] in ("notrend", "notstacked") else 1),
                                    abs(r[2]["away"])))
            return out

        def _can_qualify(s_):
            """Could this name still pass the screener's 2:1 rule from its trigger? Same test as the amber note below."""
            if s_["state"] in ("notrend", "notstacked"):
                return False
            if s_["t1"] is None:
                return True             # blue sky: targets come from extensions, so 2:1 is still possible
            entry_ = s_["px"] if s_["trigger"] is None else s_["trigger"]
            room_atr = abs(s_["t1"] - entry_) / s_["atr"] if s_.get("atr") else None
            return room_atr is None or room_atr >= SCREEN_DEFAULTS["min_rr"] * SCREEN_DEFAULTS["min_stop_atr"]

        def _wl_table(title, rows, is_long):
            if not rows:
                return ""
            chip_col = {"now": GREEN, "coiling": BLUE, "extended": AMBER, "below": AMBER, "notrend": MUTED,
                        "notstacked": MUTED}
            body = ""
            for tkr, wkpct, s_ in rows:
                col = chip_col[s_["state"]]
                chip = ("<span style='border:1px solid " + col + ";color:" + col + ";font-size:10.5px;font-weight:600;"
                        "padding:1px 7px;border-radius:4px;white-space:nowrap;'>" + s_["label"] + "</span>")
                trig = "{:,.2f}".format(s_["trigger"]) if s_["trigger"] is not None else ""
                if s_["state"] == "now":
                    if s_.get("on_screener"):
                        todo = "<span style='color:" + GREEN + ";font-weight:600;'>On the Swing Screener now</span>"
                    elif "on_screener" not in s_:
                        todo = "<span style='color:" + MUTED + ";'>In range now: check the Swing Screener</span>"
                    else:
                        todo = ("<span style='color:" + MUTED + ";'>In range by price, but not on the Swing Screener: "
                                + (s_.get("screen_why") or "it fails a rule").lower() + "</span>")
                    away = "<span style='color:" + MUTED + ";'>-</span>"
                elif s_["state"] in ("extended", "coiling"):
                    todo = (("Dip to " if is_long else "Bounce to ") + "<strong>" + trig + "</strong> (21MA), then close back "
                            + ("above" if is_long else "below"))
                    away = "{:+.1f}%".format(s_["away"])
                elif s_["state"] == "below":
                    todo = "Close back " + ("above " if is_long else "below ") + "<strong>" + trig + "</strong> (21MA)"
                    away = "{:+.1f}%".format(s_["away"])
                elif s_["state"] == "notstacked":
                    todo = ("The 21MA (<strong>{:,.2f}</strong>) has to cross " + ("above" if is_long else "below")
                            + " the 50MA (<strong>{:,.2f}</strong>)").format(s_["m21"], s_["m50"])
                    away = "<span style='color:" + MUTED + ";'>-</span>"
                else:
                    todo = ("Reclaim " if is_long else "Lose ") + "<strong>" + trig + "</strong> first"
                    away = "{:+.1f}%".format(s_["away"])
                if s_["t1"] is not None:
                    room = ("{:+.1f}%".format(s_["room"]) if is_long else "{:-.1f}%".format(-s_["room"])) \
                        + " <span style='color:" + MUTED + ";'>to " + "{:,.2f}".format(s_["t1"]) + "</span>"
                    entry_ = s_["px"] if s_["trigger"] is None else s_["trigger"]
                    room_atr = abs(s_["t1"] - entry_) / s_["atr"] if s_.get("atr") else None
                    if room_atr is not None and room_atr < SCREEN_DEFAULTS["min_rr"] * SCREEN_DEFAULTS["min_stop_atr"]:
                        room += ("<div style='color:" + AMBER + ";font-size:11px;margin-top:2px;'>only %.1f ATR away: too close for 2:1</div>"
                                 % room_atr)
                else:
                    room = "<span style='color:" + MUTED + ";'>" + ("Blue sky" if is_long else "No pivot below") + "</span>"
                body += ("<tr><td style='font-weight:700;'>" + tkr + "<div style='color:" + MUTED
                         + ";font-size:11px;font-weight:400;'>" + "{:+.1f}%".format(wkpct) + " last 5 days</div></td>"
                         "<td>" + chip + "<div style='color:" + MUTED + ";font-size:11px;margin-top:2px;'>"
                         + "{:+.1f}%".format(s_["ext"]) + " vs 21MA</div></td>"
                         "<td>" + todo + "</td>"
                         "<td style='text-align:right;'>" + away + "</td>"
                         "<td style='text-align:right;'>" + room + "</td></tr>")
            return ("<div style='font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;color:" + MUTED
                    + ";font-weight:600;margin:14px 0 8px 2px;'>" + title + "</div>"
                    "<table class='wl'><tr><th>Ticker</th><th>Where it stands</th><th>Becomes a candidate at</th>"
                    "<th style='text-align:right;'>From here</th><th style='text-align:right;'>Room to T1</th></tr>"
                    + body + "</table>")

        st.markdown("<style>.wl{width:100%;border-collapse:collapse;background:#151b26;border:1px solid #232c3d;"
                    "font-size:13.5px;}.wl th{font-size:11.5px;text-transform:uppercase;letter-spacing:0.8px;color:#a8b6c6;"
                    "padding:10px 12px;border-bottom:1px solid #232c3d;font-weight:600;text-align:left;}"
                    ".wl td{padding:9px 12px;border-bottom:1px solid #1c2434;color:#e6edf3;vertical-align:top;}</style>",
                    unsafe_allow_html=True)
        if operator:            # everything, including the shorts the screener no longer takes
            st.markdown(_wl_table("Longs to watch (last five sessions' leaders)", _wl_rows(leaders, True), True)
                        + _wl_table("Shorts to watch (research only: the screener is long-only)", _wl_rows(laggards, False), False),
                        unsafe_allow_html=True)
        else:
            _ok_rows = [r_ for r_ in _wl_rows(leaders, True) if _can_qualify(r_[2])]
            if not leaders:
                st.markdown("<div class='ns-panel' style='font-size:14px;color:#cdd8e4;'>No watchlist name is up over the "
                            "last five sessions, so there are no leaders to buy on a pullback right now.</div>", unsafe_allow_html=True)
            elif _ok_rows:
                st.markdown(_wl_table("Longs to watch (last five sessions' leaders)", _ok_rows, True), unsafe_allow_html=True)
            else:
                st.markdown("<div class='ns-panel' style='font-size:14px;color:#cdd8e4;'>None of the last five sessions' leaders can set up "
                            "at 2:1 from their entry level right now: their nearest targets are too close. The Swing Screener "
                            "will flag any that do.</div>", unsafe_allow_html=True)

    # ---------- 7. Does strength carry? ----------
    if operator:
        ROLL_WEEKS = 12
        st.markdown("<div class='ns-section' style='margin-top:22px;'>🔁 Does Strength Carry?</div>", unsafe_allow_html=True)
        st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                    "Each of the last " + str(ROLL_WEEKS) + " weeks, the six biggest gainers and losers on the watchlist were "
                    "ranked, then followed through the <em>next</em> week and compared with SPX. One week proves nothing; "
                    "a dozen at once is a lean. It answers a practical question: right now, does it pay to buy strength, "
                    "or to wait for the pullback?</p>", unsafe_allow_html=True)
        rf = None
        try:
            _spx = get_spx_daily(_wstart)
            if wo and _spx is not None:
                rf = rolling_followthrough({t_: _settled(d_) for t_, d_ in wo.items()}, _settled(_spx),
                                           n_pairs=ROLL_WEEKS, top=6, today=now_et)
        except Exception:
            rf = None

        if rf is None or rf["n"] < 3:
            st.info("Not enough weekly history to test this yet.")
        else:
            lead_pct = rf["lead_beat"] / rf["names"] * 100.0
            lag_pct = rf["lag_trail"] / rf["names"] * 100.0
            tl = tile("Leaders vs SPX", "{:+.1f} pts".format(rf["ex_lead"]), "average over %d weeks, median %+.1f" % (rf["n"], rf["med_lead"]),
                      GREEN if rf["ex_lead"] >= 0 else RED)
            tl += tile("Leaders that beat SPX", "%d of %d" % (rf["lead_beat"], rf["names"]), "%.0f%% the following week" % lead_pct,
                       GREEN if lead_pct >= 50 else RED)
            tl += tile("Laggards vs SPX", "{:+.1f} pts".format(rf["ex_lag"]), "negative means weakness continued",
                       RED if rf["ex_lag"] >= 0 else GREEN)
            tl += tile("Laggards that trailed SPX", "%d of %d" % (rf["lag_trail"], rf["names"]), "%.0f%% the following week" % lag_pct,
                       GREEN if lag_pct >= 50 else RED)
            st.markdown("<div class='ns-row'>" + tl + "</div>", unsafe_allow_html=True)

            # Names within a week move together, so the evidence is the weeks, not the 72 names. A verdict needs the
            # average gap, the typical (median) week and the share of weeks that pointed the same way to all agree.
            n_w, wl_beat, wg_trail = rf["n"], rf["weeks_lead_beat"], rf["weeks_lag_trail"]
            if rf["ex_lead"] <= -0.5 and rf["med_lead"] <= -0.3 and wl_beat <= 0.4 * n_w:
                v_head, v_tail = ("Strength has not carried",
                                  " last week's leaders trailed SPX the following week in %d of %d weeks, so buying last week's strength "
                                  "has not paid. That favors waiting for the pullback over chasing the breakout." % (n_w - wl_beat, n_w))
            elif rf["ex_lead"] >= 0.5 and rf["med_lead"] >= 0.3 and wl_beat >= 0.6 * n_w:
                v_head, v_tail = ("Strength has carried",
                                  " last week's leaders beat SPX the following week in %d of %d weeks, so buying last week's strength "
                                  "has paid. That favors buying breakouts over waiting for the pullback." % (wl_beat, n_w))
            else:
                skew = (" (the average of %+.1f is pulled around by a few big weeks)" % rf["ex_lead"]) \
                    if abs(rf["ex_lead"] - rf["med_lead"]) >= 0.3 else ""
                v_head, v_tail = ("No clear edge from strength",
                                  " last week's leaders beat SPX the following week in %d of %d weeks, and the typical week's gap "
                                  "was %+.1f pts%s." % (wl_beat, n_w, rf["med_lead"], skew))
            if rf["ex_lag"] <= -0.5 and rf["med_lag"] <= -0.3 and wg_trail >= 0.6 * n_w:
                v2 = " Weakness has continued: last week's laggards trailed SPX in %d of %d weeks." % (wg_trail, n_w)
            elif rf["ex_lag"] >= 0.5 and rf["med_lag"] >= 0.3 and wg_trail <= 0.4 * n_w:
                v2 = " Weakness has not continued: last week's laggards have tended to bounce."
            else:
                v2 = " Laggards have shown no clear pattern."
            st.markdown("<div class='ns-panel' style='border-left:3px solid " + BLUE + ";'><span style='font-size:13.5px;color:#cdd8e4;'>"
                        "<strong>" + v_head + ":</strong>" + v_tail + v2 + " "
                        + str(rf["n"]) + " weeks of six names is a small sample: read it as a lean for how to approach the screener "
                        "this month, not a rule.</span></div>", unsafe_allow_html=True)

            rows_h = ""
            for r in reversed(rf["rows"]):
                rows_h += ("<tr><td>" + (r["w0"] - pd.Timedelta(days=4)).strftime("%b %d") + " to " + r["w0"].strftime("%b %d")
                           + "</td><td style='color:" + MUTED + ";'>" + (r["w1"] - pd.Timedelta(days=4)).strftime("%b %d")
                           + " to " + r["w1"].strftime("%b %d") + "</td>"
                           "<td style='text-align:right;color:" + (GREEN if r["lead_next"] >= 0 else RED) + ";'>"
                           + "{:+.1f}%".format(r["lead_next"]) + "</td>"
                           "<td style='text-align:right;color:" + (GREEN if r["lag_next"] >= 0 else RED) + ";'>"
                           + "{:+.1f}%".format(r["lag_next"]) + "</td>"
                           "<td style='text-align:right;color:" + MUTED + ";'>" + "{:+.1f}%".format(r["idx_next"]) + "</td>"
                           "<td style='text-align:right;'>" + str(r["lead_beat"]) + " of " + str(r["top"]) + "</td>"
                           "<td style='text-align:right;'>" + str(r["lag_trail"]) + " of " + str(r["top"]) + "</td></tr>")
            st.markdown("<table class='wl'><tr><th>Ranked week</th><th>Followed week</th>"
                        "<th style='text-align:right;'>Leaders</th><th style='text-align:right;'>Laggards</th>"
                        "<th style='text-align:right;'>SPX</th><th style='text-align:right;'>Leaders beat SPX</th>"
                        "<th style='text-align:right;'>Laggards trailed SPX</th></tr>" + rows_h + "</table>",
                        unsafe_allow_html=True)

    st.markdown("<p style='color:" + MUTED + "; font-size:11.5px; text-align:center; margin-top:16px;'>"
                "This is not trading advice. This is purely for information/education.</p>", unsafe_allow_html=True)


# ==========================================
# PAGE 4: SWING SCREENER
# ==========================================
elif page_selection == "Swing Screener":

    st.title("Next Step Trading: Swing Candidates")
    st.markdown("<p style='color:" + MUTED + "; font-size:15px;'>The daily-chart version of the intraday method: "
                "a pullback into the 21MA inside an established trend, a look below and fail, a structural stop, "
                "and targets at real levels. Nothing is listed unless the reward pays for the risk.</p>",
                unsafe_allow_html=True)


    # ── Operator controls are hidden unless the passcode matches ──
    try:
        _code = st.secrets.get("SCREENER_PASSCODE", None)
    except Exception:
        _code = None
    if _code:
        _entered = st.sidebar.text_input("Operator passcode", type="password", key="scr_pass")
        operator = reader_switch(_entered == _code)
    else:
        operator = False
        st.sidebar.caption("Screener controls are locked. Add SCREENER_PASSCODE to the app secrets to unlock them.")

    # Defaults that the public view always uses
    direction, min_rr, max_ext, min_dv, req_rs = "Long", 2.0, 6.0, 20.0, True
    pos_cap, max_atr, pullback_win = 15.0, SCREEN_DEFAULTS["max_atr"], 5
    ma_targets, max_open_atr = SCREEN_DEFAULTS["ma_targets"], SCREEN_DEFAULTS["max_open_atr"]
    lookback_sessions = 20
    min_stop_atr = 0.75
    scale_plan = "50 / 25 / 25"

    if operator:
        c1, c2, c3 = st.columns(3)
        with c1:
            direction = st.radio("Setups", ["Long", "Short"], horizontal=True,
                                 help="The screener is long-only. Short is kept for research: its setup lost money in "
                                      "every year of the backtest since 2022, so the public view and the Shadow Book ignore it.")
        with c2:
            min_rr = st.number_input("Minimum R:R to T1", 1.0, 5.0, 2.0, 0.25)
            max_ext = st.number_input("Max distance from 21MA (%)", 2.0, 20.0, 6.0, 0.5)
        with c3:
            min_dv = st.number_input("Min average dollar volume ($M)", 1.0, 500.0, 20.0, 5.0)
            req_rs = st.checkbox("Require relative strength vs SPX (3 months)", value=True)
        c4, c5 = st.columns(2)
        with c4:
            pos_cap = st.number_input("Position size per candidate (% of book)", 5.0, 50.0, 15.0, 2.5,
                                      help="Flat for every candidate. The Risk column shows what each stop-out "
                                           "would cost at this size.")
        with c5:
            st.caption("Sector concentration is flagged on each row rather than filtered, so nothing "
                       "qualifying is hidden. The call is yours at the chart.")
        pullback_win = st.number_input("Setup must have fired within (sessions)", 3, 15, 5, 1,
                                       help="How recently price dipped through the 21MA. Widen it to keep setups "
                                            "on the list longer instead of ageing out after a week.")
        scale_plan = st.selectbox("Scale-out plan", ["50 / 25 / 25", "All out at T1", "Thirds", "50 / 50 at T2"],
                                  index=0,
                                  help="Share of the position taken at T1, T2 and T3. The stop moves to breakeven "
                                       "once T1 fills, which the modelling showed is worth more than the ratio itself.")
        min_stop_atr = st.number_input("Minimum stop distance (ATRs)", 0.25, 3.0, 0.75, 0.05,
                                      help="A stop closer than this gets hit by ordinary noise regardless of whether "
                                           "the setup is right, and it inflates R:R. Setups whose swing low sits "
                                           "nearer than this are rejected rather than widened, because a widened stop "
                                           "is no longer the structural level.")
        max_atr = st.number_input("Max average daily ranges to T1", 4.0, 60.0, float(SCREEN_DEFAULTS["max_atr"]), 1.0,
                                  help="One ATR is roughly one session of movement, so 8 is about a week and a half. "
                                       "A structurally valid target that sits 40 ATRs away is a position trade, not a swing.")
    else:
        st.caption("Candidates are generated from a fixed rule set: 21MA pullback in an established uptrend, "
                   "structural stop, minimum 2:1 reward to the first target, and a target reachable inside a swing timeframe.")

    @st.cache_data(ttl=300)
    def get_open_book(url):
        """Tickers already held, so a repeat candidate is not mistaken for a new idea."""
        try:
            b = pd.read_csv(url).dropna(subset=["Ticker"])
        except Exception:
            return {}
        b["Ticker"] = b["Ticker"].astype(str).str.strip().str.upper()
        b["Status"] = b["Status"].astype(str).str.strip().str.upper()
        out = {}
        for _, r in b[b["Status"] == "OPEN"].iterrows():
            try:
                out[r["Ticker"]] = dict(entry=float(r["Entry"]),
                                        sector=str(r.get("Sector", "") or "").strip(),
                                        opened=str(r.get("Date_Opened", "") or "").strip())
            except Exception:
                continue
        return out

    open_book = get_open_book(SWING_SHEET_URL)

    @st.cache_data(ttl=300)
    def get_book_dates(url):
        """Every ticker and open date in the Swing Book, to mark which screener trades were taken."""
        try:
            b = pd.read_csv(url).dropna(subset=["Ticker"])
            b["Ticker"] = b["Ticker"].astype(str).str.strip().str.upper()
            b["Date_Opened_dt"] = parse_date_col(b["Date_Opened"])
            return b[["Ticker", "Date_Opened_dt"]]
        except Exception:
            return None

    _book_dates = get_book_dates(SWING_SHEET_URL) if operator else None

    end_str = (pd.Timestamp.now().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    data = get_universe_ohlc(tuple(UNIVERSE), end_str)
    if data and SCREEN_DEFAULTS.get("universe") == "wide":        # mid and small caps too, from Dec 3, 2026
        _more = get_universe_ohlc(tuple(sorted(EXTRA_SECTORS)), end_str)
        data = dict(data, **(_more or {}))
    if not data:
        st.warning("Market data could not be loaded right now. Wait a moment and reload.")
        st.stop()

    # While the cash session is open, today's daily bar is unfinished: its close is
    # just the current price, so entries, stops, R:R and ATR would all drift through
    # the day. Drop it and work from the last completed session instead, which keeps
    # this list identical from one close to the next.
    try:
        now_et = pd.Timestamp.now(tz="US/Eastern")
    except Exception:
        now_et = pd.Timestamp.now()
    session_live = (now_et.weekday() < 5) and (9 <= now_et.hour < 16)
    today_d = now_et.normalize().date()
    if session_live:
        trimmed = {}
        for t, df in data.items():
            if len(df) and df.index[-1].date() == today_d:
                df = df.iloc[:-1]
            if len(df) > 120:
                trimmed[t] = df
        data = trimmed
    asof = None
    for df in data.values():
        d = df.index[-1].date()
        asof = d if asof is None or d > asof else asof

    spx_3m = None
    sx = None
    try:
        sx = fetch_history("^SPX", period="6mo", interval="1d")
        if sx is not None and len(sx) > 65:
            spx_3m = (float(sx["Close"].iloc[-1]) / float(sx["Close"].iloc[-64]) - 1.0) * 100.0
    except Exception:
        pass

    # SPX's regime at the close these setups were judged on, and at any earlier signal date (for the still-valid list)
    _spx_c = _daily_by_date(sx) if sx is not None else pd.Series(dtype=float)
    _spx_tag_now = spx_tag_at(_spx_c, asof) if (asof is not None and len(_spx_c)) else None

    pivots = swing_pivots

    def scan(t, df, want_long):
        # the settings on this page, handed to the shared rules
        return screen_setup(t, df, want_long, dict(min_dv=min_dv, max_ext=max_ext, pullback_win=pullback_win,
                                                   req_rs=req_rs, min_stop_atr=min_stop_atr, min_rr=min_rr,
                                                   max_atr=max_atr, pos_cap=pos_cap, ma_targets=ma_targets,
                                                   max_open_atr=max_open_atr), spx_3m)

    want_long = (direction == "Long")
    hits = []
    for t, df in data.items():
        try:
            r = scan(t, df, want_long)
            if r:
                hits.append(r)
        except Exception:
            continue
    for r in hits:
        held = open_book.get(r["t"])
        r["held"] = held is not None
        r["book_entry"] = held["entry"] if held else None
    # new ideas first, then held names, each by R:R
    hits.sort(key=lambda r: (r["held"], -r["rr"]))
    for r in hits:                      # mid and small caps carry their own sector names
        if r.get("sec") == "Other" and r["t"] in EXTRA_SECTORS:
            r["sec"] = EXTRA_SECTORS[r["t"]]

    # ---- sector and industry rotation (computed here so today's setups can carry their group's status) ----
    @st.cache_data(ttl=3600)
    def get_rotation_closes(tickers, start_str):
        d_ = fetch_many_ohlc(list(tickers), start_str, adjusted=True)
        return {t_: _daily_by_date(df_) for t_, df_ in d_.items()}
    try:
        _rot_c = get_rotation_closes(tuple(["SPY"] + [g_[1] for g_ in ROTATION_GROUPS]),
                                     (pd.Timestamp.now() - pd.Timedelta(days=200)).strftime("%Y-%m-%d"))
        rot = rotation_table(_rot_c, "SPY", asof)
    except Exception:
        rot = []
    _rot_by = {x_["etf"]: x_ for x_ in rot}
    # When the S&P 500 itself is weak (heavy megacaps falling), most groups can be "ahead" of it, so only the best few
    # count: the six strongest leaders (1 and 3 months combined) that are also above their own 50MA, and the four
    # groups rotating in fastest over the last month.
    top_lead = [x_ for x_ in sorted(rot, key=lambda x_: -(x_["r1"] + x_["r3"])) if x_["status"] == "Leading" and x_["above50"]][:6]
    top_rot = [x_ for x_ in rot if x_["status"] == "Rotating in"][:4]
    _top_etfs = {x_["etf"] for x_ in top_lead + top_rot}

    def group_chip(sec):
        g_ = _rot_by.get(SECTOR_GROUP_ETF.get(sec, ""))
        if not g_ or g_["etf"] not in _top_etfs:
            return ""
        col = STATUS_COL[g_["status"]]
        return ("<span title='" + g_["name"] + " (" + g_["etf"] + ") against SPY: " + "{:+.1f}".format(g_["r1"]) + " pts over 1 month, "
                + "{:+.1f}".format(g_["r3"]) + " over 3 months.' style='border:1px solid " + col + "; color:" + col
                + "; font-size:9.5px; font-weight:600; padding:1px 6px; border-radius:4px; margin-left:8px;'>"
                + ("LEADING GROUP" if g_["status"] == "Leading" else "GROUP ROTATING IN") + "</span>")

    # Live from Dec 3, 2026: a setup only counts when its group is strong (beat SPY over the last month and closed
    # above its own 50MA), the same test the backtest used. Names you already hold stay listed either way.
    left_out = []
    if SCREEN_DEFAULTS.get("group_filter") and rot:
        def _strong(sec):
            g_ = _rot_by.get(SECTOR_GROUP_ETF.get(sec, ""))
            return bool(g_ and g_["r1"] > 0 and g_["above50"])
        left_out = [r for r in hits if not r["held"] and not _strong(r["sec"])]
        hits = [r for r in hits if r["held"] or _strong(r["sec"])]


    # Concentration control: best R:R per sector first, then allocation budget
    # Sector concentration is now shown rather than enforced. The screen's job is to
    # surface every qualifying setup; whether a second name in a group is one idea or
    # two is a judgement to make at the chart, not a rule that hides candidates.
    book_sector_count = {}
    for _tk, _info in open_book.items():
        _s = UNIVERSE_SECTORS.get(_tk) or _info.get("sector") or "Other"
        book_sector_count[_s] = book_sector_count.get(_s, 0) + 1

    chosen, alloc = [], 0.0
    for r in hits:
        r["sector_held"] = book_sector_count.get(r["sec"], 0)
        size = r["size"]
        if alloc + size > 100.0:
            size = max(0.0, 100.0 - alloc)
        if size < 2.0 and not r["held"]:
            continue
        r = dict(r, size=size)
        alloc += size if not r["held"] else 0.0
        chosen.append(r)

    st.caption((("Data through the close of %s. " % asof.strftime("%a %b %d")) if asof else "")
               + ("The current session is excluded until it settles, so this list will not change during the day. "
                  if session_live else "")
               + "Scanned %d names (large, mid and small caps). %d setup%s qualified in a strong group."
               % (len(data), len(hits), "" if len(hits) == 1 else "s")
               + ((" %d more passed the setup rules but sit in a group that is not strong: %s." % (
                   len(left_out), ", ".join(r_["t"] for r_ in left_out[:12]) + (" and others" if len(left_out) > 12 else "")))
                  if left_out else ""))

    # ---- Earlier setups are tracked by the screener record (get_shadow_trades), shown as Open Screener Trades below ----
    valid_rows = []
    if not chosen:
        if True:
            st.info("Nothing qualifies today. That is a valid result: with no clean pullbacks on offer, "
                    "the honest answer is no trade rather than a lower bar.")
    else:
        rows = ""
        for r in chosen:
            t1, t2, t3 = (list(r["tg"]) + [None, None, None])[:3]
            sz = "{:.1f}%".format(r["size"])
            rk_val = r["size"] * abs(r["px"] - r["stop"]) / r["px"]   # % of book lost if the stop is hit
            _shares = {"50 / 25 / 25": (50, 25, 25), "All out at T1": (100, 0, 0),
                       "Thirds": (33, 33, 34), "50 / 50 at T2": (50, 50, 0)}[scale_plan]
            _plan = " / ".join(str(s) + "%" for s in _shares if s > 0)

            def _tgt(v, r_):
                """A target further than the T1 limit is the runner's, not a forecast: say so, with its price below."""
                if not v:
                    return "-"
                if r_.get("atr") and abs(v - r_["px"]) / r_["atr"] > SCREEN_DEFAULTS["max_atr"]:
                    return ("<span style='color:" + BLUE + ";'>runner</span><div style='font-size:10.5px;'>"
                            + "{:,.2f}".format(v) + "</div>")
                return "{:,.2f}".format(v)
            _vo = ("-" if r["held"] else "{:,.2f} to {:,.2f}".format(r["open_lo"], r["open_hi"]))
            _mark = ""
            if r.get("sector_held") and not r["held"]:
                _mark += ("<span style='border:1px solid " + AMBER + "; color:" + AMBER + "; font-size:9.5px; "
                          "font-weight:600; padding:1px 6px; border-radius:4px; margin-left:8px;'>"
                          + ("HOLD %d IN SECTOR" % r["sector_held"]) + "</span>")
            _mark += spx_chip(_spx_tag_now) + group_chip(r["sec"])
            if r["held"]:
                _mark = ("<span style='border:1px solid " + AMBER + "; color:" + AMBER + "; font-size:9.5px; "
                         "font-weight:600; padding:1px 6px; border-radius:4px; margin-left:8px;'>IN BOOK @ "
                         + "{:,.2f}".format(r["book_entry"]) + "</span>")
            rows += ("<tr><td style='font-weight:700;'>" + r["t"] + _mark + "</td>"
                     "<td style='color:" + MUTED + ";'>" + r["sec"] + "</td>"
                     "<td style='text-align:right;'>" + "{:,.2f}".format(r["px"]) + "</td>"
                     "<td style='text-align:right;color:" + MUTED + ";white-space:nowrap;'>" + _vo + "</td>"
                     "<td style='text-align:right;color:" + RED + ";'>" + "{:,.2f}".format(r["stop"]) + "</td>"
                     "<td style='text-align:right;color:" + GREEN + ";'>" + "{:,.2f}".format(t1) + "</td>"
                     "<td style='text-align:right;color:" + MUTED + ";'>" + _tgt(t2, r) + "</td>"
                     "<td style='text-align:right;color:" + MUTED + ";'>" + _tgt(t3, r) + "</td>"
                     "<td style='text-align:right;font-weight:700;color:" + AMBER + ";'>" + "{:.1f}".format(r["rr"]) + "</td>"
                     "<td style='text-align:right;'>" + sz + "</td>"
                     "<td style='text-align:right;color:" + MUTED + ";'>" + "{:.2f}%".format(rk_val) + "</td>"
                     "<td style='text-align:right;color:" + MUTED + ";'>" + "{:+.1f}%".format(r["ext"]) + "</td>"
                     "<td style='text-align:right;color:" + (AMBER if r["stop_atr"] < 1.0 else MUTED) + ";'>"
                     + "{:.2f}".format(r["stop_atr"]) + "</td>"
                     "<td style='text-align:right;color:" + (AMBER if r["atr_t1"] > 20 else MUTED) + ";'>"
                     + "{:.0f}".format(r["atr_t1"]) + "</td>"
                     "<td style='text-align:right;color:" + MUTED + ";'>" + _plan + "</td></tr>")
        st.markdown("<table class='ns-tbl'><tr>"
                    "<th style='text-align:left;'>Ticker</th><th style='text-align:left;'>Sector</th>"
                    "<th style='text-align:right;'>Entry</th><th style='text-align:right;'>Valid open</th>"
                    "<th style='text-align:right;'>Stop</th>"
                    "<th style='text-align:right;'>T1</th><th style='text-align:right;'>T2</th>"
                    "<th style='text-align:right;'>T3</th><th style='text-align:right;'>R:R</th>"
                    "<th style='text-align:right;'>Size</th><th style='text-align:right;'>Risk</th>"
                    "<th style='text-align:right;'>vs 21MA</th>"
                    "<th style='text-align:right;'>Stop ATRs</th><th style='text-align:right;'>ATRs to T1</th>"
                    "<th style='text-align:right;'>Scale out</th>"
                    "</tr>" + rows + "</table>", unsafe_allow_html=True)

        # Two different scopes were being mixed here: the candidates in the table above,
        # and everything already held in the book. Report them separately.
        new_rows = [r for r in chosen if not r["held"]]
        new_alloc = sum(r["size"] for r in new_rows)
        new_risk = sum(r["size"] / 100.0 * (abs(r["px"] - r["stop"]) / r["px"]) * 100.0 for r in new_rows)
        new_sectors = len({r["sec"] for r in new_rows})
        book_sectors = len({(UNIVERSE_SECTORS.get(tk) or info.get("sector") or "Other")
                            for tk, info in open_book.items()})
        alloc_col = GREEN if new_alloc <= 100 else RED

        st.markdown("<div class='ns-row' style='margin-top:10px;'>"
                    + tile("New Ideas", str(len(new_rows)),
                           "%d already in the book" % (len(chosen) - len(new_rows)),
                           GREEN if new_rows else MUTED)
                    + tile("If All Taken", "{:.0f}%".format(new_alloc),
                           "added to the book, new ideas only", alloc_col)
                    + tile("Added Risk", "{:.1f}%".format(new_risk),
                           "if every new stop hit", AMBER)
                    + tile("Already Open", str(len(open_book)),
                           "positions across %d sector%s" % (book_sectors, "" if book_sectors == 1 else "s"))
                    + tile("New Idea Sectors", str(new_sectors),
                           "groups the new ideas sit in")
                    + "</div>", unsafe_allow_html=True)

        st.markdown("<div class='ns-panel' style='margin-top:8px;border-left:3px solid " + BLUE + ";'>"
                    "<span style='font-size:13.5px;color:#cdd8e4;'><strong>Size</strong> is a flat share of the book for every candidate, so the risk on each trade depends on how far its stop sits. "
                    "<strong>Risk</strong> is what a stop-out would cost as a percentage of the book: a tight stop risks little but is easier for ordinary noise to take out, so read it alongside Stop ATRs. "
                    "<strong>Stops</strong> "
                    "sit under the swing low that produced the pullback; <strong>targets</strong> are prior pivot highs, "
                    "or fib extensions where price is in blue sky. A row marked <strong>IN BOOK</strong> is a position you "
                    "already hold: its entry and targets are recalculated from the latest close, so they will not "
                    "match your fill. <strong>Valid open</strong> is the range of opening prices at which a new candidate still "
                    "clears the minimum R:R and the minimum stop distance with its stop and T1 left where they are; outside it, the setup is no longer the one screened. <strong>Stop ATRs</strong> is how far the stop sits from entry in average daily ranges: "
                    "under about 1.0 and ordinary noise takes it out, which also flatters the R:R. "
                    "<strong>ATRs to T1</strong> is the distance to the first "
                    "target measured in average daily ranges, which is roughly the number of sessions it would take: "
                    "a $75 target on a volatile $400 stock can be nearer in practice than a $20 target on a quiet one. "
                    "<strong>Scale out</strong> is the share of the position taken at T1, T2 and T3. "
                    "The stop moves to breakeven as soon as T1 fills, which matters more to the result than the "
                    "ratio does.</span></div>", unsafe_allow_html=True)

    # ---- Sector rotation panel ----
    if rot:
        def _names(lst_):
            return ", ".join(x_["name"] + " (" + x_["etf"] + ") <span style='color:" + MUTED + ";'>"
                             + "{:+.1f}".format(x_["r1"]) + " / " + "{:+.1f}".format(x_["r3"]) + "</span>" for x_ in lst_) or "none"
        n_ahead = sum(1 for x_ in rot if x_["r1"] > 0 and x_["r3"] > 0)
        st.markdown("<div class='ns-section' style='margin-top:22px;'>🔄 Where The Strength Is</div>", unsafe_allow_html=True)
        st.markdown("<div class='ns-panel' style='font-size:14px;color:#cdd8e4;line-height:1.7;'>"
                    "<strong style='color:" + GREEN + ";'>Strongest groups</strong> (ahead of the S&P 500 over 1 and 3 months, and "
                    "above their own 50MA): " + _names(top_lead)
                    + "<br><strong style='color:" + BLUE + ";'>Rotating in fastest</strong> (behind over 3 months, ahead over the last month): "
                    + _names(top_rot)
                    + "<br><span style='color:" + MUTED + ";font-size:12.5px;'>Points vs SPY over 1 month / 3 months. "
                    + ("%d of %d groups are ahead of SPY on both, which usually means SPY's biggest names are the weak ones, so only "
                       "the strongest few are listed." % (n_ahead, len(rot)) if n_ahead > len(rot) / 2 else
                       "%d of %d groups are ahead of SPY on both." % (n_ahead, len(rot)))
                    + "</span></div>", unsafe_allow_html=True)
        with st.expander("All %d groups, strongest last month first" % len(rot)):
            rr_ = ""
            for x_ in rot:
                col = STATUS_COL[x_["status"]]
                rr_ += ("<tr><td>" + x_["name"] + " <span style='color:" + MUTED + ";'>" + x_["etf"] + "</span></td>"
                        "<td style='color:" + MUTED + ";'>" + x_["group"] + "</td>"
                        "<td style='color:" + col + ";font-weight:600;'>" + x_["status"] + "</td>"
                        "<td style='text-align:right;color:" + (GREEN if x_["r1"] >= 0 else RED) + ";'>" + "{:+.1f}".format(x_["r1"]) + "</td>"
                        "<td style='text-align:right;color:" + (GREEN if x_["r3"] >= 0 else RED) + ";'>" + "{:+.1f}".format(x_["r3"]) + "</td>"
                        "<td style='text-align:center;'>" + ("✓" if x_["above50"] else "<span style='color:" + MUTED + ";'>✗</span>") + "</td></tr>")
            st.markdown("<table class='ns-tbl'><tr><th style='text-align:left;'>Group</th><th style='text-align:left;'>Type</th>"
                        "<th style='text-align:left;'>Status</th><th style='text-align:right;'>1 month vs SPY (pts)</th>"
                        "<th style='text-align:right;'>3 months vs SPY (pts)</th><th>Above its 50MA</th></tr>" + rr_ + "</table>"
                        "<p style='color:" + MUTED + ";font-size:12.5px;margin:6px 2px 0 2px;'>Each group's return minus the S&P 500's "
                        "(SPY) over the last 21 and 63 sessions, at the same close as the setups above. A setup in a leading group, "
                        "or one rotating in, is tagged on the list above.</p>", unsafe_allow_html=True)

    # ---- Open screener trades: every setup the screener raised that is still being managed by its rules ----
    # The same record as the Shadow Book on the Swing Book page (entered at the next open if it lands in the valid
    # range, 50 / 25 / 25 at the targets, stop to breakeven once T1 prints), whether or not anyone took it.
    if want_long:
        st.markdown("<div class='ns-section' style='margin-top:22px;'>&#128203; Open Screener Trades</div>", unsafe_allow_html=True)
        try:
            _e, _l, _d = shadow_clock()
            sh_all = get_shadow_trades(_e, _l, _d, SHADOW_CACHE_VERSION)
        except Exception as e_:
            sh_all = None
            if operator:
                st.warning("The screener record could not be built: %s: %s" % (type(e_).__name__, str(e_)[:160]))
        if sh_all is None:
            st.info("The screener record could not be loaded right now. Reload in a minute.")
        else:
            live_l = [x_ for x_ in sh_all if x_["status"] == "Open" and x_["side"] == "Long"]
            live_l.sort(key=lambda x_: -pd.Timestamp(x_["signal_date"]).toordinal())
            st.markdown("<p style='color:" + MUTED + "; font-size:14px; margin:-4px 0 12px 2px;'>"
                        "Every setup the screener has raised that is <strong>still open by its own rules</strong>, whether or not "
                        "it is in the book. Each one entered at the next open after it fired (only if that open was inside the "
                        "valid range), sells half at T1 and a quarter at T2, and moves the stop to breakeven once T1 prints. "
                        "<strong>P&amp;L</strong> counts what has been sold at its target and the rest at the last completed close.</p>",
                        unsafe_allow_html=True)
            if not live_l:
                st.info("No screener trade is open right now: every setup it raised has hit its stop or its last target.")
            else:
                rows_o = ""
                for x_ in live_l:
                    held = x_["t"] in open_book
                    chip = ("<span style='border:1px solid " + AMBER + "; color:" + AMBER + "; font-size:9.5px; font-weight:600; "
                            "padding:1px 6px; border-radius:4px; margin-left:8px;'>IN BOOK</span>") if held else ""
                    stop_now = x_["entry"] if x_["hits"] >= 1 else x_["stop"]
                    stop_h = ("<span style='color:" + AMBER + ";'>" + "{:,.2f}".format(stop_now) + "</span>"
                              "<div style='font-size:10.5px;color:" + MUTED + ";'>breakeven, was " + "{:,.2f}".format(x_["stop"]) + "</div>") if x_["hits"] >= 1 \
                        else ("<span style='color:" + RED + ";'>" + "{:,.2f}".format(stop_now) + "</span>")
                    t1_, t2_, t3_ = target_cells(x_)
                    pl = x_["result"]
                    r_ = x_.get("r_mult")
                    rows_o += ("<tr><td style='font-weight:700;'>" + x_["t"] + chip
                               + (spx_chip(spx_tag_at(_spx_c, x_["signal_date"])) if len(_spx_c) else "") + "</td>"
                               "<td style='color:" + MUTED + ";'>" + str(x_.get("sec") or "") + "</td>"
                               "<td style='color:" + MUTED + ";'>" + pd.Timestamp(x_["signal_date"]).strftime("%a %b %d") + "</td>"
                               "<td style='text-align:right;'>" + "{:,.2f}".format(x_["entry"]) + "</td>"
                               "<td style='text-align:right;'>" + stop_h + "</td>"
                               "<td style='text-align:right;'>" + t1_ + "</td><td style='text-align:right;'>" + t2_ + "</td>"
                               "<td style='text-align:right;'>" + t3_ + "</td>"
                               "<td style='text-align:right;'>" + "{:,.2f}".format(x_["last"]) + "</td>"
                               "<td style='text-align:right;font-weight:600;color:" + (GREEN if pl >= 0 else RED) + ";'>" + "{:+.1f}%".format(pl) + "</td>"
                               "<td style='text-align:right;color:" + (GREEN if (r_ or 0) >= 0 else RED) + ";'>"
                               + ("{:+.2f}R".format(r_) if r_ is not None else "-") + "</td></tr>")
                st.markdown("<table class='ns-tbl'><tr><th style='text-align:left;'>Ticker</th><th style='text-align:left;'>Sector</th>"
                            "<th style='text-align:left;'>Fired</th><th style='text-align:right;'>Entry</th>"
                            "<th style='text-align:right;'>Stop now</th><th style='text-align:right;'>T1</th>"
                            "<th style='text-align:right;'>T2</th><th style='text-align:right;'>T3</th>"
                            "<th style='text-align:right;'>Last close</th><th style='text-align:right;'>P&amp;L</th>"
                            "<th style='text-align:right;'>R</th></tr>" + rows_o + "</table>", unsafe_allow_html=True)
                n_t1 = sum(1 for x_ in live_l if x_["hits"] >= 1)
                n_up = sum(1 for x_ in live_l if x_["result"] > 0)
                st.markdown("<p style='color:" + MUTED + "; font-size:12.5px; margin:6px 2px 0 2px;'>"
                            + "%d open: %d in profit, %d past T1 and riding a breakeven stop. " % (len(live_l), n_up, n_t1)
                            + "&#10003; marks a target that has been hit. <strong>runner</strong> marks a target further than the "
                              "screener's limit for T1, kept for the last quarter rather than forecast. <strong>IN BOOK</strong> marks a name "
                              "the Swing Book holds; its entry and exits there may differ. R is the P&amp;L divided by the risk from the "
                              "entry to the original stop. Hypothetical: fills at the open, and a bar touching both the stop and a "
                              "target counts as a stop.</p>", unsafe_allow_html=True)

            # Raised but not entered: today's new setups waiting for the open, and recent ones whose next open landed
            # outside the valid range, so the rules never entered them.
            cut_ = pd.Timestamp.now().normalize() - pd.Timedelta(days=30)
            ne_l = [x_ for x_ in sh_all if x_["side"] == "Long" and x_["status"] in ("Pending", "Skipped")
                    and pd.Timestamp(x_["signal_date"]) >= cut_]
            ne_l.sort(key=lambda x_: (0 if x_["status"] == "Pending" else 1, -pd.Timestamp(x_["signal_date"]).toordinal()))
            if ne_l:
                rows_n = ""
                for x_ in ne_l:
                    held = x_["t"] in open_book
                    chip = ("<span style='border:1px solid " + AMBER + "; color:" + AMBER + "; font-size:9.5px; font-weight:600; "
                            "padding:1px 6px; border-radius:4px; margin-left:8px;'>IN BOOK</span>") if held else ""
                    t1_, t2_, t3_ = target_cells(x_, hit_mark=False)
                    if x_["status"] == "Pending":
                        op_h = "<span style='color:" + MUTED + ";'>next open</span>"
                        why_h = "<span style='color:" + GREEN + ";font-weight:600;'>Pending</span><div style='font-size:10.5px;color:" + MUTED + ";'>enters at the next open if inside the range</div>"
                    else:
                        op_h = "{:,.2f}".format(x_["entry"])
                        if x_.get("beyond_stop"):
                            why_ = "Opened through the stop"
                        else:
                            why_ = "Opened %s the range" % x_.get("gap", "outside")
                        wi = x_.get("what_if_r")
                        why_h = ("<span style='color:" + AMBER + ";font-weight:600;'>" + why_ + "</span>"
                                 + ("<div style='font-size:10.5px;color:" + MUTED + ";'>taken anyway: " + "{:+.2f}R".format(wi) + " so far</div>" if wi is not None else ""))
                    rows_n += ("<tr><td style='font-weight:700;'>" + x_["t"] + chip + "</td>"
                               "<td style='color:" + MUTED + ";'>" + pd.Timestamp(x_["signal_date"]).strftime("%a %b %d") + "</td>"
                               "<td style='text-align:right;'>" + "{:,.2f}".format(x_["signal_px"]) + "</td>"
                               "<td style='text-align:right;'>" + "{:,.2f} to {:,.2f}".format(x_["open_lo"], x_["open_hi"]) + "</td>"
                               "<td style='text-align:right;'>" + op_h + "</td>"
                               "<td style='text-align:right;color:" + RED + ";'>" + "{:,.2f}".format(x_["stop"]) + "</td>"
                               "<td style='text-align:right;'>" + t1_ + "</td><td style='text-align:right;'>" + t2_ + "</td>"
                               "<td style='text-align:right;'>" + t3_ + "</td><td>" + why_h + "</td></tr>")
                st.markdown("<div style='font-size:11.5px;text-transform:uppercase;letter-spacing:1px;color:" + MUTED + ";margin:18px 0 4px 2px;'>"
                            "Raised but not entered, last 30 days</div>"
                            "<table class='ns-tbl'><tr><th style='text-align:left;'>Ticker</th><th style='text-align:left;'>Fired</th>"
                            "<th style='text-align:right;'>Close that day</th><th style='text-align:right;'>Valid entry</th>"
                            "<th style='text-align:right;'>Next open</th><th style='text-align:right;'>Stop</th>"
                            "<th style='text-align:right;'>T1</th><th style='text-align:right;'>T2</th><th style='text-align:right;'>T3</th>"
                            "<th style='text-align:left;'>Status</th></tr>" + rows_n + "</table>"
                            "<p style='color:" + MUTED + ";font-size:12.5px;margin:6px 2px 0 2px;'>The rules only enter a setup when the "
                            "next open lands inside its valid entry range. These did not (or are waiting for that open), so they are not "
                            "in the record above. <strong>Taken anyway</strong> is what entering at that open would have done so far, in "
                            "R of the risk planned at the signal.</p>", unsafe_allow_html=True)
            if operator:
                rec_c = [x_ for x_ in sh_all if x_["status"] == "Closed" and x_["side"] == "Long"]
                rec_c.sort(key=lambda x_: -pd.Timestamp(x_["exit_date"]).toordinal())
                with st.expander("Closed screener trades (%d, operator only)" % len(rec_c)):
                    rr_c = ""
                    for x_ in rec_c[:30]:
                        how = x_["how"]
                        o_col = RED if how == "Stopped out" else (AMBER if how.startswith("Breakeven") else GREEN)
                        t1_, t2_, t3_ = target_cells(x_)
                        rr_c += ("<tr><td style='font-weight:700;'>" + x_["t"] + ("<span style='border:1px solid " + AMBER + "; color:" + AMBER
                                 + "; font-size:9.5px; font-weight:600; padding:1px 6px; border-radius:4px; margin-left:8px;'>TAKEN</span>"
                                 if book_match(x_, _book_dates) else "") + "</td>"
                                 "<td style='color:" + MUTED + ";'>" + pd.Timestamp(x_["signal_date"]).strftime("%b %d") + "</td>"
                                 "<td style='text-align:right;'>" + "{:,.2f}".format(x_["entry"]) + "</td>"
                                 "<td style='text-align:right;color:" + RED + ";'>" + "{:,.2f}".format(x_["stop"]) + "</td>"
                                 "<td style='text-align:right;'>" + t1_ + "</td><td style='text-align:right;'>" + t2_ + "</td>"
                                 "<td style='text-align:right;'>" + t3_ + "</td>"
                                 "<td style='color:" + o_col + ";font-weight:600;'>" + how + "</td>"
                                 "<td style='color:" + MUTED + ";'>" + pd.Timestamp(x_["exit_date"]).strftime("%b %d") + "</td>"
                                 "<td style='text-align:right;color:" + (GREEN if x_["result"] >= 0 else RED) + ";'>" + "{:+.1f}%".format(x_["result"]) + "</td>"
                                 "<td style='text-align:right;'>" + ("{:+.2f}R".format(x_["r_mult"]) if x_.get("r_mult") is not None else "-") + "</td></tr>")
                    st.markdown("<table class='ns-tbl'><tr><th style='text-align:left;'>Ticker</th><th style='text-align:left;'>Fired</th>"
                                "<th style='text-align:right;'>Entry</th><th style='text-align:right;'>Stop</th><th style='text-align:right;'>T1</th><th style='text-align:right;'>T2</th>"
                                "<th style='text-align:right;'>T3</th><th style='text-align:left;'>Outcome</th><th style='text-align:left;'>Closed</th>"
                                "<th style='text-align:right;'>P&amp;L</th><th style='text-align:right;'>R</th></tr>" + rr_c + "</table>"
                                "<p style='color:" + MUTED + ";font-size:12.5px;margin:6px 2px 0 2px;'>The 30 most recent. <strong>TAKEN</strong> "
                                "marks one your book opened within a week of the signal. The full record, with averages and your "
                                "judgment against it, is in the Shadow Book on the Swing Book page.</p>", unsafe_allow_html=True)

    st.markdown("<p style='color:" + MUTED + "; font-size:11.5px; text-align:center; margin-top:16px;'>"
                "A screen is a starting point, not a trade list. Check earnings dates before entering anything. "
                "This is not trading advice. This is purely for information/education.</p>", unsafe_allow_html=True)