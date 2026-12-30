# Stock Price Prediction

A Jupyter Notebook project that retrieves historical Indian stock prices from the Upstox API and compares three prediction models:

- LSTM
- XGBoost
- LightGBM
- Inverse-RMSE weighted ensemble model

The models use the previous 60 closing prices to predict the next closing price.

## Features

- Retrieves historical stock candles from Upstox
- Converts timestamps to the Asia/Kolkata timezone
- Uses an 80/20 chronological train-validation split
- Scales prices using `MinMaxScaler`
- Trains LSTM, XGBoost, and LightGBM models
- Calculates RMSE for every model
- Combines predictions using inverse-RMSE weights
- Saves trained models for later use
- Visualizes actual and predicted prices

## Requirements

- Python 3.10 or 3.11
- Jupyter Notebook or VS Code Jupyter support
- An Upstox developer account
- A valid Upstox access token

Install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install pandas numpy matplotlib requests python-dotenv scikit-learn keras tensorflow xgboost lightgbm joblib jupyter
```

## Upstox API Implementation

### 1. Create an Upstox developer application

1. Log in to the Upstox developer portal.
2. Create or open a developer application.
3. Configure the redirect URL.
4. Generate an API key and API secret.
5. Complete the OAuth login flow and obtain an access token.
6. Store the access token as an environment variable.

The notebook does not expose the API key or access token directly.

### 2. Configure the access token

Create a `.env` file in the notebook directory:

```text
UPSTOX_ACCESS_TOKEN=your_upstox_access_token
```

The notebook loads it using:

```python
from dotenv import load_dotenv

load_dotenv()
access_token = os.getenv("UPSTOX_ACCESS_TOKEN")
```

If the access token is missing or expired, the notebook raises an error.

### 3. Choose an instrument

Set the Upstox instrument key:

```python
instrument_key = "NSE_EQ|INE009A01021"
```

The example instrument key refers to NSE stock information. Replace it with the instrument key for the intended stock.

The pipe character must be URL-encoded because it is reserved in URLs:

```python
from urllib.parse import quote

encoded_key = quote(instrument_key, safe="")
```

For example:

```text
NSE_EQ|INE009A01021
```

is encoded as:

```text
NSE_EQ%7CINE009A01021
```

### 4. Configure the request

```python
interval = "day"
from_date = "2020-01-01"
to_date = pd.Timestamp.now(
    tz="Asia/Kolkata"
).date().isoformat()
```

The API endpoint is:

```text
https://api.upstox.com/v2/historical-candle/{instrument_key}/{interval}/{to_date}/{from_date}
```

Supported intervals include `day`, `week`, and `month`.

### 5. Send the API request

```python
response = requests.get(
    url,
    headers={
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    },
    timeout=30,
)
```

The request returns a JSON response containing OHLC candle data.

### 6. Validate the response

The notebook validates HTTP status codes and checks for an Upstox success response:

```python
response.raise_for_status()
payload = response.json()

if payload.get("status") != "success":
    raise RuntimeError(f"Upstox API error: {payload}")
```

If no candles are returned, the notebook raises an error.

### 7. Convert candles into a DataFrame

Upstox candles are converted into:

| Column | Description |
|---|---|
| Timestamp | Candle timestamp |
| Open | Opening price |
| High | Highest price |
| Low | Lowest price |
| Close | Closing price |
| Volume | Traded volume |
| OpenInterest | Open interest |
| Date | Converted India timestamp |

The prices are sorted chronologically before model training:

```python
df = df.sort_values("Date").reset_index(drop=True)
```

## Running the Notebook

1. Open the notebook in VS Code or Jupyter.
2. Select the Python virtual environment.
3. Add the `UPSTOX_ACCESS_TOKEN` to `.env`.
4. Update `instrument_key` if necessary.
5. Run all notebook cells in order.
6. Inspect the RMSE results and prediction chart.

## Data Preparation

The notebook:

1. Creates a `Close` and `Date` DataFrame.
2. Orders the rows chronologically.
3. Uses the first 80% of rows for training.
4. Uses the remaining 20% for validation.
5. Fits `MinMaxScaler` only on the training portion.
6. Creates sliding 60-day sequences.

## LSTM Configuration

The LSTM model uses:

- Two LSTM layers
- 50 units in each LSTM layer
- A 60-row input sequence
- Mean squared error loss
- The Adam optimizer
- A batch size of 1
- One training epoch

Keras sequences use float32 tensors:

```python
x_train_data = np.asarray(
    x_train_data,
    dtype=np.float32
).reshape(-1, 60, 1)
```

## XGBoost Configuration

The XGBoost model uses a 60-value feature window and is configured with:

- 300 estimators
- A 0.03 learning rate
- Maximum depth of 3
- Regularization
- Squared-error objective

## LightGBM Configuration

The LightGBM model uses:

- 300 estimators
- A 0.05 learning rate
- 31 leaves
- The previous 60 closing prices as features

## Combined Model

The combined prediction is weighted using inverse RMSE:

```python
inverse_rmse = np.array([
    1 / lstm_rmse,
    1 / xgb_rmse,
    1 / lgbm_rmse,
])
weights = inverse_rmse / inverse_rmse.sum()
```

This gives more weight to models with lower validation RMSE.

## Saving and Loading Models

Run the final model-saving cell to create the `models` directory.

Load the saved artifacts with:

```python
import joblib
from keras.models import load_model

lstm_model = load_model("models/lstm_model.keras")
xgboost_model = joblib.load("models/xgboost_model.joblib")
lgbm_model = joblib.load("models/lightgbm_model.joblib")
scaler = joblib.load("models/stock_price_scaler.joblib")
weights = joblib.load("models/combined_model_weights.joblib")
```

## Limitations

- Access tokens and API credentials expire and must be renewed.
- Historical API availability depends on the Upstox plan and instrument.
- RMSE compares validation prices rather than realized profit.
- A model with more training epochs or a larger dataset may behave differently.
- Stock markets have unpredictable factors that historical price patterns cannot fully capture.
- Predictions should not be used as financial advice.

## Security

Do not commit `.env` or access tokens to Git.

Add the following to `.gitignore`:

```text
.env
*.ipynb_checkpoints/
__pycache__/
.venv/
models/
```
