import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import time
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Real-time Stock Monitor",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
    font-weight: bold;
}
.metric-container {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 10px;
    margin: 0.5rem 0;
}
.prediction-box {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 1rem;
    border-radius: 10px;
    text-align: center;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

class RealTimeStockPredictor:
    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def create_features(self, data):
        df = data.copy()
        
        df['Returns'] = df['Close'].pct_change()
        df['SMA_5'] = df['Close'].rolling(5).mean()
        df['SMA_10'] = df['Close'].rolling(10).mean()
        df['RSI'] = self.calculate_rsi(df['Close'])
        df['Volatility'] = df['Returns'].rolling(10).std()
        
        df['Hour'] = df.index.hour if hasattr(df.index, 'hour') else 12
        df['DayOfWeek'] = df.index.dayofweek if hasattr(df.index, 'dayofweek') else 1
        
        return df
    
    def calculate_rsi(self, prices, period=14):
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)
    
    def prepare_data(self, df):
        """Prepare data for training"""
        feature_cols = ['Returns', 'SMA_5', 'SMA_10', 'RSI', 'Volatility', 'Hour', 'DayOfWeek']
        
        for col in feature_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mean() if col != 'Hour' else 12)
        
        X = df[feature_cols].values
        y = df['Close'].shift(-1).values
        
        valid_idx = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[valid_idx]
        y = y[valid_idx]
        
        return X[:-1], y[:-1]
    
    def train(self, df):
        try:
            df_features = self.create_features(df)
            X, y = self.prepare_data(df_features)
            
            if len(X) > 10:
                X_scaled = self.scaler.fit_transform(X)
                self.model.fit(X_scaled, y)
                self.is_trained = True
                return True
            return False
        except Exception as e:
            st.error(f"Training error: {str(e)}")
            return False
    
    def predict(self, df):
        if not self.is_trained:
            return None, None
        
        try:
            df_features = self.create_features(df)
            
            latest_data = df_features.iloc[-1:].copy()
            feature_cols = ['Returns', 'SMA_5', 'SMA_10', 'RSI', 'Volatility', 'Hour', 'DayOfWeek']
            
            for col in feature_cols:
                if col in latest_data.columns:
                    latest_data[col] = latest_data[col].fillna(
                        latest_data[col].mean() if col != 'Hour' else 12
                    )
            
            X_latest = latest_data[feature_cols].values
            X_latest_scaled = self.scaler.transform(X_latest)
            
            prediction = self.model.predict(X_latest_scaled)[0]
            current_price = df['Close'].iloc[-1]
            confidence = min(95, max(60, 85 - abs((prediction - current_price) / current_price) * 100))
            
            return prediction, confidence
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            return None, None

@st.cache_data(ttl=60)
def fetch_stock_data(symbol, period="5d"):
    """Fetch stock data with caching"""
    try:
        stock = yf.Ticker(symbol)
        data = stock.history(period=period, interval="5m")
        if data.empty:
            return None
        return data
    except Exception as e:
        st.error(f"Error fetching data for {symbol}: {str(e)}")
        return None

def main():
    st.markdown('<h1 class="main-header">Real-time Stock Price Monitor</h1>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("Configuration")
        
        popular_stocks = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "NVDA", "META", "NFLX"]
        selected_stock = st.selectbox("Select Stock Symbol", popular_stocks, index=0)
        
        custom_symbol = st.text_input("Or enter custom symbol:", placeholder="e.g., SPY")
        if custom_symbol:
            selected_stock = custom_symbol.upper()
        
        auto_refresh = st.checkbox("Auto-refresh (30s)", value=True)
        
        if st.button("Refresh Now"):
            st.cache_data.clear()
            st.rerun()
        
        st.markdown("---")
        st.markdown("**Model Info:**")
        st.info("Using Linear Regression with technical indicators for price prediction")
    
    if 'predictor' not in st.session_state:
        st.session_state.predictor = RealTimeStockPredictor()
    
    with st.spinner(f"Fetching data for {selected_stock}..."):
        data = fetch_stock_data(selected_stock, period="5d")
    
    if data is None or data.empty:
        st.error(f"Could not fetch data for {selected_stock}. Please check the symbol and try again.")
        return
    
    if not st.session_state.predictor.is_trained:
        with st.spinner("Training prediction model..."):
            training_success = st.session_state.predictor.train(data)
            if not training_success:
                st.warning("Could not train model with available data. Showing data without predictions.")
    
    current_price = data['Close'].iloc[-1]
    prev_price = data['Close'].iloc[-2] if len(data) > 1 else current_price
    price_change = current_price - prev_price
    price_change_pct = (price_change / prev_price) * 100 if prev_price != 0 else 0
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label=f"{selected_stock} Current Price",
            value=f"${current_price:.2f}",
            delta=f"{price_change:+.2f} ({price_change_pct:+.1f}%)"
        )
    
    with col2:
        st.metric(
            label="Day High",
            value=f"${data['High'].max():.2f}"
        )
    
    with col3:
        st.metric(
            label="Day Low",
            value=f"${data['Low'].min():.2f}"
        )
    
    with col4:
        volume = data['Volume'].iloc[-1]
        st.metric(
            label="Volume",
            value=f"{volume:,.0f}"
        )
    
    prediction, confidence = st.session_state.predictor.predict(data)
    
    if prediction is not None:
        pred_change = prediction - current_price
        pred_change_pct = (pred_change / current_price) * 100
        
        st.markdown(f"""
        <div class="prediction-box">
            <h3>Next 5-Min Prediction</h3>
            <h2>${prediction:.2f}</h2>
            <p>Expected change: {pred_change:+.2f} ({pred_change_pct:+.1f}%)</p>
            <p>Confidence: {confidence:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
    
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Price Action', 'Volume', 'Technical Indicators'),
        vertical_spacing=0.08,
        row_heights=[0.6, 0.2, 0.2]
    )
    
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    data_with_features = st.session_state.predictor.create_features(data)
    
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data_with_features['SMA_5'],
            name='SMA 5',
            line=dict(color='orange', width=1)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data_with_features['SMA_10'],
            name='SMA 10',
            line=dict(color='red', width=1)
        ),
        row=1, col=1
    )
    
    colors = ['red' if close < open else 'green' 
              for close, open in zip(data['Close'], data['Open'])]
    
    fig.add_trace(
        go.Bar(
            x=data.index,
            y=data['Volume'],
            name='Volume',
            marker_color=colors
        ),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data_with_features['RSI'],
            name='RSI',
            line=dict(color='purple')
        ),
        row=3, col=1
    )
    
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    
    fig.update_layout(
        title=f'{selected_stock} - Real-time Analysis',
        xaxis_rangeslider_visible=False,
        height=800,
        showlegend=True
    )
    
    fig.update_xaxes(title_text="Time", row=3, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1)
    
    st.plotly_chart(fig, use_container_width=True)
    
    with st.expander("Recent Data"):
        recent_data = data.tail(10)[['Open', 'High', 'Low', 'Close', 'Volume']].round(2)
        st.dataframe(recent_data, use_container_width=True)
    
    if auto_refresh:
        time.sleep(1)
        st.rerun()
    
    st.markdown("---")
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.caption(f"Last updated: {current_time} | Data provided by Yahoo Finance")

if __name__ == "__main__":
    main()