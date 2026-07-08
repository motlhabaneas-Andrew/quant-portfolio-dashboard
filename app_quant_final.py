import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from io import BytesIO

st.set_page_config(page_title="Quant Portfolio Risk Dashboard", layout="wide")
st.title("📊 Quant Portfolio Risk & Stress Test Dashboard")
st.markdown("**Built by Andrew Sello Motlhobane**")

# ================== 0. ABOUT SECTION FOR NON-TECHNICAL PEOPLE ==================
with st.expander("ℹ️ What is this? Click for Non-Technical Summary", expanded=True):
    st.markdown("""
    ### Portfolio Optimizer - In Plain English
    
    **The Problem:** Investing is hard. Put too much in one place = risky. Pick bad assets = low returns.
    
    **What this tool does:**
    1. **Finds the Best Mix**: Uses math to tell you what % to put in JSE Stocks, US Stocks, Bonds, Gold, USD/ZAR to get max return for min risk.
    2. **Shows Risk**: Tells you "Worst Drop Ever" and "Bad Month" so you know the downside before you invest.
    3. **Stress Tests for SA**: Use the slider to see "What if the Rand crashes 10%?" This is what banks do before a crisis.
    4. **Exports to Excel**: One-click report for clients or managers.
    
    **How to use:** Pick assets + date range in the left sidebar 👈 Everything updates automatically.
    """)


# ================== 1. SIDEBAR ==================
st.sidebar.header("⚙️ Portfolio Setup")
asset_universe = {
    'JSE Top 40': ['NPN.JO', 'CFR.JO', 'SBK.JO', 'BHP.JO'],
    'S&P 500 / ETFs': ['AAPL', 'MSFT', 'VOO'],
    'Global Bonds': ['AGG', 'TLT', 'BND'],
    'FX / Commodities': ['USDZAR=X', 'EURUSD=X', 'GLD']
}
all_tickers = [t for group in asset_universe.values() for t in group]
selected_assets = st.sidebar.multiselect("Pick assets", options=all_tickers, default=['AAPL', 'VOO', 'AGG', 'USDZAR=X', 'NPN.JO'])
lookback_days = st.sidebar.slider("Lookback Period (days)", 252, 1260, 504, help="More years = more data, but less relevant")

# ================== 2. DATA ==================
@st.cache_data
def download_data(tickers, days):
    end = datetime.now()
    start = end - timedelta(days=days)
    data = pd.DataFrame()
    for ticker in tickers:
        try:
            t = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if not t.empty:
                data[ticker] = t['Close']
        except:
            st.warning(f"Could not download {ticker}. Skipping it.")
    return data.dropna(how='all').ffill()

if len(selected_assets) < 2:
    st.warning("Please select at least 2 assets to run optimization")
    st.stop()

data = download_data(selected_assets, lookback_days)
returns = data.pct_change().dropna()

# FIX: Make sure we only use assets that actually downloaded
selected_assets = returns.columns.tolist() 
mean_returns, cov_matrix = returns.mean(), returns.cov()


# ================== 3. OPTIMIZATION ==================
def portfolio_performance(w): 
    r = np.sum(mean_returns * w) * 252
    v = np.sqrt(np.dot(w.T, np.dot(cov_matrix * 252, w)))
    return r, v, r/v if v!=0 else 0

res = minimize(lambda w: -portfolio_performance(w)[2], [1./len(selected_assets)]*len(selected_assets), 
               method='SLSQP', bounds=[(0,1)]*len(selected_assets), constraints={'type':'eq','fun':lambda x: np.sum(x)-1})
opt_weights = res.x
opt_return, opt_vol, opt_sharpe = portfolio_performance(opt_weights)

res = minimize(lambda w: -portfolio_performance(w)[2], [1./len(selected_assets)]*len(selected_assets), 
               method='SLSQP', bounds=[(0,1)]*len(selected_assets), constraints={'type':'eq','fun':lambda x: np.sum(x)-1})
opt_weights = res.x
opt_return, opt_vol, opt_sharpe = portfolio_performance(opt_weights)


# ================== 4. KEY METRICS WITH TOOLTIPS ==================
st.subheader("Key Portfolio Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Expected Return", f"{opt_return:.2%}", help="Average yearly return if this portfolio was held")
col2.metric("Risk / Volatility", f"{opt_vol:.2%}", help="How much the portfolio jumps up and down. Lower = safer")
col3.metric("Sharpe Ratio", f"{opt_sharpe:.2f}", help="Reward per unit of risk. Like 'km per liter'. Higher is better")
col4.metric("Diversification", f"{len(selected_assets)} Assets", help="Number of assets. More = usually safer")

# ================== 5. RISK METRICS RENAMED ==================
port_returns_daily = returns.dot(opt_weights)
cum_returns = (1 + port_returns_daily).cumprod()
max_dd = (cum_returns / cum_returns.cummax() - 1).min()
var_95 = np.percentile(port_returns_daily, 5)
cvar_95 = port_returns_daily[port_returns_daily <= var_95].mean()

st.subheader("Downside Risk")
m1,m2,m3 = st.columns(3)
m1.metric("Worst Drop Ever", f"{max_dd:.2%}", help="Biggest peak-to-trough loss in history")
m2.metric("Bad Month 95%", f"{var_95:.2%}", help="95% of the time, you won't lose more than this in a month")
m3.metric("Avg Bad Month", f"{cvar_95:.2%}", help="If things go really bad, this is the average loss")

# ================== 6. WEIGHTS ==================
st.subheader("Optimal Portfolio Weights")
weights_df = pd.DataFrame({'Asset': selected_assets, 'Weight': opt_weights}).sort_values('Weight', ascending=False)
fig_w = px.bar(weights_df, x='Asset', y='Weight', text=weights_df['Weight'].apply(lambda x: f'{x:.1%}'), title="The 'Best Recipe' from the model")
fig_w.update_layout(yaxis_tickformat='.0%')
st.plotly_chart(fig_w, use_container_width=True)

# ================== 7. BACKTEST ==================
st.subheader("Portfolio Backtest")
st.plotly_chart(px.line(cum_returns, title="Growth of R1 invested over time"), use_container_width=True)

# ================== 8. CORRELATION ==================
st.subheader("Asset Correlation Matrix")
st.plotly_chart(px.imshow(returns.corr(), text_auto=".2f", color_continuous_scale='RdBu_r', title="How assets move together. Red = move together, Blue = diversify"), use_container_width=True)

# ================== 9. EFFICIENT FRONTIER ==================
st.subheader("Efficient Frontier - All 'Best' Portfolios")
target_returns = np.linspace(mean_returns.min()*252, mean_returns.max()*252, 30)
ef_vols = []
for tr in target_returns:
    res_ef = minimize(lambda w: portfolio_performance(w)[1], [1./len(selected_assets)]*len(selected_assets),
                      method='SLSQP', bounds=[(0,1)]*len(selected_assets), 
                      constraints=[{'type':'eq','fun':lambda x: np.sum(x)-1},{'type':'eq','fun':lambda x: portfolio_performance(x)[0]-tr}])
    ef_vols.append(res_ef.fun)
fig_ef = go.Figure()
fig_ef.add_trace(go.Scatter(x=ef_vols, y=target_returns, mode='lines', name='Efficient Frontier'))
fig_ef.add_trace(go.Scatter(x=[opt_vol], y=[opt_return], mode='markers', marker=dict(color='red', size=14), name='Your Optimal Portfolio'))
fig_ef.update_layout(xaxis_title="Risk", yaxis_title="Return")
st.plotly_chart(fig_ef, use_container_width=True)

# ================== 10. STRESS TEST ==================
st.subheader("🌍 Stress Test: USDZAR Shock")
shock = st.slider("Simulate USDZAR % Shock", -20, 20, -10, help="See what happens if the Rand strengthens or weakens")
if 'USDZAR=X' in selected_assets:
    idx = selected_assets.index('USDZAR=X')
    stressed_returns = returns.copy()
    stressed_returns.iloc[:, idx] += shock/100
    stressed_port = stressed_returns.dot(opt_weights)
    stressed_cum = (1+stressed_port).cumprod()
    stressed_dd = (stressed_cum / stressed_cum.cummax() - 1).min()
    st.metric(f"Max Drawdown after {shock}% Rand shock", f"{stressed_dd:.2%}")
else:
    st.info("Add 'USDZAR=X' to assets to enable Rand stress test")

# ================== 11. EXPORT ==================
st.subheader("Export Results")
output = BytesIO()
with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
    weights_df.to_excel(writer, sheet_name='Weights', index=False)
    cum_returns.to_frame("Cumulative Return").to_excel(writer, sheet_name='Backtest')
    returns.corr().to_excel(writer, sheet_name='Correlation')
output.seek(0)
st.download_button("📥 Download Excel Report", data=output, file_name="Andrew_Quant_Dashboard_Report.xlsx", 
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
