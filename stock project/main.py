import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import yfinance as yf

# Download real stock data (Apple)
data = yf.download("AAPL", start="2023-01-01", end="2024-01-01")

# Reset index
data = data.reset_index()

# Use only Date and Close
data['Date'] = pd.to_datetime(data['Date'])
data['Date'] = data['Date'].map(lambda x: x.toordinal())

X = data[['Date']]
Y = data['Close']

# Train model
model = LinearRegression()
model.fit(X, Y)

# Predict next day
future = np.array([[data['Date'].max() + 1]])
prediction = model.predict(future)

print("Predicted Next Day Price:", prediction[0])

# Moving Average
data['MA'] = data['Close'].rolling(window=10).mean()

# Plot
plt.figure(figsize=(10,5))
plt.plot(data['Close'], label="Actual Price")
plt.plot(data['MA'], label="Moving Average")
plt.legend()
plt.title("Stock Price Prediction (Advanced)")
plt.show()