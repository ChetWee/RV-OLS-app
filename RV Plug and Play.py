import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

st.set_page_config(page_title="Plug and Play", layout="wide")

@st.cache_data(show_spinner=False)
def fetch_prices(tickers: list[str], period: str = "3y", interval: str = "1d") -> pd.DataFrame:
    data = yf.download(tickers, period=period, interval=interval, auto_adjust=False, progress=False)
    # yfinance returns MultiIndex columns when multiple tickers; we only need 'Close'
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:
        close = data
        if "Close" in close.columns:
            close = close["Close"]
    # Ensure columns match tickers order and drop all-NA rows
    close = close.loc[:, [t for t in tickers if t in close.columns]].dropna(how="all")
    return close


def last_window_fit(y: pd.Series, x: pd.Series, window: int):
    df = pd.concat([y, x], axis=1).dropna()
    if len(df) < window:
        return None
    last_win = df.iloc[-window:]
    Xw = add_constant(last_win.iloc[:, 1].values)
    yw = last_win.iloc[:, 0].values
    model = OLS(yw, Xw)
    res = model.fit()
    b0, b1 = float(res.params[0]), float(res.params[1])
    r2 = float(res.rsquared)
    return {
        "b0": b0,
        "b1": b1,
        "r2": r2,
        "last_window_df": last_win.rename(columns={last_win.columns[0]: "y", last_win.columns[1]: "x"})
    }


def rolling_ols_residuals(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    # Align and drop NA
    df = pd.concat([y, x], axis=1).dropna()
    y = df.iloc[:, 0]
    x = df.iloc[:, 1]
    resid = pd.Series(index=y.index, dtype=float)
    for i in range(window - 1, len(y)):
        yi = y.iloc[i - window + 1:i + 1]
        xi = x.iloc[i - window + 1:i + 1]
        X = add_constant(xi.values)
        model = OLS(yi.values, X)
        res = model.fit()
        resid.iloc[i] = yi.iloc[-1] - (res.params[0] + res.params[1] * xi.iloc[-1])
    return resid


def plot_ols_scatter(last_fit: dict, y_label: str, x_label: str):
    lw = last_fit["last_window_df"]
    b0, b1, r2 = last_fit["b0"], last_fit["b1"], last_fit["r2"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(lw["x"], lw["y"], s=30, alpha=0.7)
    x_min, x_max = lw["x"].min(), lw["x"].max()
    xs = np.linspace(x_min, x_max, 200)
    ys = b0 + b1 * xs
    ax.plot(xs, ys, color="black", label="OLS fit (last window)")
    ax.scatter(lw["x"].iloc[-1], lw["y"].iloc[-1], color="red", label="Latest")
    ax.set_title(f"{y_label} ~ {x_label} | β={b1:.3f}, R²={r2:.3f}")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    # Show axes in percentage terms (returns)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend()
    fig.tight_layout()
    return fig


def plot_cumresid_with_bands(resid: pd.Series, window: int, display_days: int | None = None):
    cum_resid_full = resid.dropna().cumsum()
    # Limit display range by days if requested
    if display_days is not None and not cum_resid_full.empty:
        cutoff = cum_resid_full.index.max() - pd.Timedelta(days=display_days)
        cum_resid = cum_resid_full.loc[cum_resid_full.index >= cutoff]
    else:
        cum_resid = cum_resid_full

    rmean = cum_resid.rolling(window).mean()
    rstd = cum_resid.rolling(window).std(ddof=0)
    plus1, minus1 = rmean + rstd, rmean - rstd
    plus2, minus2 = rmean + 2 * rstd, rmean - 2 * rstd
    # z-score of cumulative residuals (on displayed span)
    z = (cum_resid - rmean) / rstd
    z_latest = float(z.dropna().iloc[-1]) if not z.dropna().empty else np.nan

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(cum_resid.index, cum_resid.values, color="C0", lw=1.8, label="Cumulative residual")
    ax.plot(rmean.index, rmean.values, color="black", lw=1.5, label="Rolling mean")
    # ±1σ in grey
    ax.plot(plus1.index, plus1.values, color="grey", alpha=0.6, lw=0.8)
    ax.plot(minus1.index, minus1.values, color="grey", alpha=0.6, lw=0.8)
    # ±2σ in red
    ax.plot(plus2.index, plus2.values, color="red", alpha=0.7, lw=1.0)
    ax.plot(minus2.index, minus2.values, color="red", alpha=0.7, lw=1.0)
    if not cum_resid.empty:
        ax.scatter(cum_resid.index[-1], cum_resid.values[-1], color="red")
    title_text = f"Cumulative Residuals ({window}D) | Z-Score = {z_latest:.2f}"
    ax.set_title(title_text)
    ax.set_ylabel("Cumulative residual")
    # Show y-axis in percentage terms
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig, z_latest

# UI
st.title("Relative-Value: Plug and Play")
colA, colB, colC = st.columns([1, 1, 1])
with colA:
    t1 = st.text_input("Asset 1 (dependent)", value="GC=F")
with colB:
    t2 = st.text_input("Asset 2 (independent)", value="SI=F")
with colC:
    model_window = st.radio("Model window", options=[21, 63, 252], index=1, format_func=lambda x: {21:"Short (21D)", 63:"Medium (63D)", 252:"Long (252D)"}[x])

st.caption("Data source: yfinance Close prices → log returns")

if t1 and t2:
    tickers = [t1.strip(), t2.strip()]
    prices = fetch_prices(tickers, period="5y", interval="1d")
    if prices.empty or len(prices.columns) < 2:
        st.error("Insufficient price data returned. Check tickers.")
        st.stop()

    # Compute log returns
    rets = np.log(prices).diff().dropna()
    y = rets.iloc[:, 0]
    x = rets.iloc[:, 1]

    # Fit and plots for selected window
    fit = last_window_fit(y, x, model_window)
    if fit is None:
        st.error(f"Not enough data for window {model_window}D. Try shorter period or ensure sufficient history.")
        st.stop()

    resid = rolling_ols_residuals(y, x, model_window)

    # Display range per model: 21 -> 1y, 63 -> 2y, 252 -> full
    display_days = {21: 365, 63: 730, 252: None}[model_window]

    # Render plots
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("OLS fit (last window)")
        fig1 = plot_ols_scatter(fit, y_label=tickers[0], x_label=tickers[1])
        st.pyplot(fig1, clear_figure=True)
    with c2:
        st.subheader("Cumulative residuals (rolling OLS)")
        fig2, z_latest = plot_cumresid_with_bands(resid, model_window, display_days=display_days)
        st.pyplot(fig2, clear_figure=True)
        st.info(f"Latest z-score (cumulative residuals, {model_window}D): {z_latest:.2f}")

    # Rich/Cheap interpretation replacing summary
    st.divider()
    st.subheader("Rich vs Cheap (based on z-score sign)")
    if np.isnan(z_latest):
        st.warning("Interpretation unavailable: insufficient data for z-score.")
    else:
        if z_latest > 1.5:
            st.success(f"{tickers[0]} is RICH vs {tickers[1]}")
        elif z_latest < -1.5:
            st.success(f"{tickers[0]} is CHEAP vs {tickers[1]}")
        else:
            st.info("Neutral: no rich/cheap tilt detected.")
