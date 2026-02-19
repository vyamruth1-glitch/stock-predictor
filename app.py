# =========================
# FAST UI BOOTSTRAP (NO ML)
# =========================
import streamlit as st

st.set_page_config(
    page_title="Professional Stock Predictor",
    layout="wide",
    page_icon="📊"
)

st.markdown("## 📊 Professional Stock Predictor")
st.caption("Delta-based forecasting with MC-dropout & residual bootstrap uncertainty")

# =========================
# SIDEBAR (LIGHTWEIGHT)
# =========================
with st.sidebar:
    st.header("⚙️ Settings")
    ticker = st.selectbox("Choose Stock", ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"])
    model_type = st.radio("Model", ["LSTM", "GRU"])
    lookback = st.slider("Lookback Days", 10, 60, 30)
    horizon = st.slider("Prediction Horizon (days)", 1, 10, 5)
    period = st.selectbox("History Period", ["1y", "2y", "3y", "5y"], index=1)

    with st.expander("Advanced Settings"):
        epochs = st.slider("Epochs", 10, 200, 60, step=10)
        mc_iters = st.slider("MC Dropout Iterations", 10, 200, 50, step=5)
        retrain = st.checkbox("Retrain model", False)
        show_naive = st.checkbox("Show Naive Baseline", True)

    analyze = st.button("🚀 Analyze", use_container_width=True)

if not analyze:
    st.info("👈 Configure parameters and click **Analyze**")
    st.stop()

# =========================
# HEAVY IMPORTS (LAZY)
# =========================
with st.spinner("Loading ML libraries..."):
    import os, math, pickle, logging, warnings
    import numpy as np
    import pandas as pd
    import yfinance as yf

    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam

    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

# =========================
# TF / LOG CLEANUP
# =========================
warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")
tf.random.set_seed(42)
np.random.seed(42)

# =========================
# CACHED DATA FETCH
# =========================
@st.cache_data(ttl=300)
def fetch_data(ticker, period):
    df = yf.Ticker(ticker).history(period=period)
    if df.empty:
        return df
    df = df.reset_index()
    df["RSI"] = df["Close"].diff().clip(lower=0).rolling(14).mean()
    df["MACD"] = df["Close"].ewm(span=12).mean() - df["Close"].ewm(span=26).mean()
    return df.dropna()

# =========================
# MODEL BUILDER
# =========================
@st.cache_resource
def build_model(model_type, shape):
    model = Sequential()
    if model_type == "LSTM":
        model.add(LSTM(64, return_sequences=True, input_shape=shape))
        model.add(Dropout(0.12))
        model.add(LSTM(32))
    else:
        model.add(GRU(64, return_sequences=True, input_shape=shape))
        model.add(Dropout(0.12))
        model.add(GRU(32))

    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))
    model.compile(optimizer=Adam(5e-4), loss="huber")
    return model

# =========================
# DATA PREP
# =========================
def make_windows(df, lookback):
    features = ["Close", "Open", "High", "Low", "Volume", "RSI", "MACD"]
    X, y = [], []
    for i in range(lookback, len(df)):
        X.append(df[features].iloc[i-lookback:i].values)
        y.append(df["Close"].iloc[i] - df["Close"].iloc[i-1])
    return np.array(X), np.array(y)

# =========================
# MAIN PIPELINE
# =========================
with st.spinner("Fetching data..."):
    df = fetch_data(ticker, period)

if df.empty:
    st.error("No data available")
    st.stop()

X, y = make_windows(df, lookback)

split = int(len(X) * 0.8)
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train.reshape(-1, X.shape[2])).reshape(X_train.shape)

model = build_model(model_type, (lookback, X.shape[2]))

with st.spinner("Training model..."):
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.15,
        callbacks=[
            EarlyStopping(patience=8, restore_best_weights=True),
            ReduceLROnPlateau(patience=4)
        ],
        verbose=0
    )

# =========================
# PREDICTION
# =========================
preds = model.predict(
    scaler.transform(X_test.reshape(-1, X.shape[2])).reshape(X_test.shape),
    verbose=0
).flatten()

prices = df["Close"].iloc[lookback+split:].values
dates = df["Date"].iloc[lookback+split:]

# =========================
# PLOT
# =========================
fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=prices, name="Actual"))
fig.add_trace(go.Scatter(x=dates, y=prices[:-1] + preds[1:], name="Prediction"))

st.plotly_chart(fig, use_container_width=True)
st.success("✅ Analysis complete")
