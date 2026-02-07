# Time Series Forecasting: Airline Passengers with ARIMA

This project demonstrates a time series forecasting analysis using the ARIMA (AutoRegressive Integrated Moving Average) model to predict airline passenger numbers. The process involves data loading, preprocessing, transformation, stationarity testing, model training, evaluation, and future forecasting.

## Table of Contents
1.  [Setup and Library Imports](#setup-and-library-imports)
2.  [Data Loading and Initial Exploration](#data-loading-and-initial-exploration)
3.  [Data Transformation (Log Transformation)](#data-transformation-log-transformation)
4.  [Checking for Stationarity (ADF Test)](#checking-for-stationarity-adf-test)
5.  [Achieving Stationarity (Differencing)](#achieving-stationarity-differencing)
6.  [Data Splitting (Train-Test Split)](#data-splitting-train-test-split)
7.  [ARIMA Model Training](#arima-model-training)
8.  [Forecasting and Inverse Transformation](#forecasting-and-inverse-transformation)
9.  [Model Evaluation](#model-evaluation)
10. [Visualization of Forecast](#visualization-of-forecast)
11. [Future Forecasting](#future-forecasting)

## 1. Setup and Library Imports

This section ensures that all necessary libraries are installed and imported for the time series analysis.

-   **`!pip install statsmodels`**: Installs the `statsmodels` library, crucial for ARIMA models and other statistical analyses. The output indicates it's already satisfied, meaning it's installed.

-   **Library Imports**: Essential libraries such as `pandas` for data manipulation, `numpy` for numerical operations, `matplotlib.pyplot` for plotting, `statsmodels.tsa.stattools.adfuller` for stationarity testing, `statsmodels.tsa.arima.model.ARIMA` for the forecasting model, and `sklearn.metrics` for model evaluation metrics are imported.

```python
!pip install statsmodels
# Output: Requirement already satisfied: statsmodels ...

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
```

## 2. Data Loading and Initial Exploration

This step handles uploading the dataset and preparing it for analysis.

-   **Upload File**: Uses `google.colab.files` to allow the user to upload `airline-passengers.csv`.

-   **Load and Preprocess Data**: The CSV is loaded into a pandas DataFrame. The 'month' column is converted to datetime objects and set as the DataFrame index. The 'total_passengers' column is renamed to 'Passengers' for clarity. The first few rows are displayed to verify the data structure.

```python
from google.colab import files
uploaded = files.upload()
# Output: Saving airline-passengers.csv to airline-passengers (1).csv

df = pd.read_csv("airline-passengers.csv")
df['month'] = pd.to_datetime(df['month'])
df.set_index('month', inplace=True)
df.rename(columns={'total_passengers': 'Passengers'}, inplace=True)
df.head()
```

| month      | Passengers |
|:-----------|-----------:|
| 1949-01-01 |        112 |
| 1949-02-01 |        118 |
| 1949-03-01 |        132 |
| 1949-04-01 |        129 |
| 1949-05-01 |        121 |

## 3. Data Transformation (Log Transformation)

To stabilize the variance and linearize the trend often present in time series data, a natural logarithm transformation is applied to the 'Passengers' column.

-   **Log Transform**: A new column `Log_Passengers` is created by applying `np.log()`.
-   **Visualize Transformed Data**: The log-transformed data is plotted to observe the new trend.

```python
df['Log_Passengers'] = np.log(df['Passengers'])

plt.figure(figsize=(10,5))
plt.plot(df['Log_Passengers'])
plt.title("Log-Transformed Passenger Data")
plt.xlabel("Year")
plt.ylabel("Log(Passengers)")
plt.grid(False)
plt.show()
```

## 4. Checking for Stationarity (ADF Test)

Stationarity is a crucial assumption for many time series models like ARIMA. The Augmented Dickey-Fuller (ADF) test is used to check for its presence.

-   **`adf_test` Function**: A function is defined to perform the ADF test and print the ADF statistic and p-value.
-   **Test on `Log_Passengers`**: The test is applied to the `Log_Passengers` series. A high p-value (typically > 0.05) suggests non-stationarity.

```python
def adf_test(series):
    result = adfuller(series.dropna())
    print("ADF Statistic:", result[0])
    print("p-value:", result[1])

adf_test(df['Log_Passengers'])
# Output:
# ADF Statistic: -1.7170170891069683
# p-value: 0.4223667747703874
```
As the p-value (0.422) is greater than 0.05, the `Log_Passengers` series is not stationary.

## 5. Achieving Stationarity (Differencing)

To make the time series stationary, differencing is applied. This involves subtracting the previous observation from the current observation.

-   **Differencing**: New columns `Log_Diff` and `Passengers_diff` are created by applying `.diff()` to `Log_Passengers` and `Passengers` respectively. NaN values resulting from differencing are dropped.
-   **Plot Differenced Data**: The `Passengers_diff` series is plotted.
-   **ADF Test on Differenced Data**: The ADF test is reapplied to `Log_Diff` to confirm stationarity.

```python
df['Log_Diff'] = df['Log_Passengers'].diff()
df['Passengers_diff']=df['Passengers'].diff()
df = df.dropna()

plt.figure(figsize=(10,5))
plt.plot(df['Passengers_diff'])
plt.title("Differenced Log Passenger Series")
plt.grid(False)
plt.show()

adf_test(df['Log_Diff'])
# Output:
# ADF Statistic: -2.5883018438388983
# p-value: 0.0954392223674691
```
The p-value for `Log_Diff` is 0.095, which is still greater than 0.05, suggesting that a single differencing might not be sufficient for strict stationarity, or further analysis (like seasonal differencing) might be needed. However, for this demonstration, we proceed with this differenced series for the ARIMA model's 'I' component.

## 6. Data Splitting (Train-Test Split)

The dataset is divided into training and testing sets to evaluate the model's performance on unseen data.

-   **Split Data**: 80% of the `Log_Passengers` data is used for training (`train`), and the remaining 20% is used for testing (`test`).

```python
train_size = int(len(df) * 0.8)

train = df['Log_Passengers'][:train_size]
test = df['Log_Passengers'][train_size:]
```

## 7. ARIMA Model Training

An ARIMA model is trained on the log-transformed training data.

-   **Model Initialization and Fit**: An `ARIMA` model is initialized with `order=(3,1,3)`. This means:
    -   `p=3`: AutoRegressive (AR) order of 3 (number of lagged observations).
    -   `d=1`: Integrated (I) order of 1 (number of times differencing is applied).
    -   `q=3`: Moving Average (MA) order of 3 (number of lagged forecast errors).
    The model is then fitted to the `train` data.
-   **Model Summary**: The `model_fit.summary()` provides a detailed overview of the model, including coefficients, standard errors, p-values, and diagnostic statistics.

```python
model = ARIMA(train, order=(3,1,3))
model_fit = model.fit()

print(model_fit.summary())
```

```
SARIMAX Results                                
==============================================================================
Dep. Variable:         Log_Passengers   No. Observations:                  112
Model:                 ARIMA(3, 1, 3)   Log Likelihood                 112.648
Date:                Mon, 02 Feb 2026   AIC                           -211.295
Time:                        16:54:06   BIC                           -192.329
Sample:                    05-01-1949   HQIC                          -203.601
                         - 08-01-1958                                         
Covariance Type:                  opg                                         
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
ar.L1          0.7679      0.087      8.861      0.000       0.598       0.938
ar.L2          0.5807      0.128      4.538      0.000       0.330       0.832
ar.L3         -0.8079      0.086     -9.423      0.000      -0.976      -0.640
ma.L1         -0.8475      0.192     -4.404      0.000      -1.225      -0.470
ma.L2         -0.8852      0.332     -2.666      0.008      -1.536      -0.234
ma.L3          0.9542      0.180      5.291      0.000       0.601       1.308
sigma2         0.0073      0.002      4.564      0.000       0.004       0.010
===================================================================================
Ljung-Box (L1) (Q):                   0.35   Jarque-Bera (JB):                 5.16
Prob(Q):                              0.56   Prob(JB):                         0.08
Heteroskedasticity (H):               0.90   Skew:                             0.26
Prob(H) (two-sided):                  0.74   Kurtosis:                         2.08
===================================================================================
```

## 8. Forecasting and Inverse Transformation

Forecasts are generated from the trained model and then transformed back to the original scale.

-   **Generate Forecasts**: `model_fit.forecast()` predicts `steps=len(test)` values.
-   **Inverse Transform**: `np.exp()` is applied to both the `log_forecast` and the `test` set to convert them back to the original passenger count scale.

```python
log_forecast = model_fit.forecast(steps=len(test))

forecast = np.exp(log_forecast)
actual = np.exp(test)
```

## 9. Model Evaluation

The accuracy of the ARIMA model's predictions is assessed using standard error metrics.

-   **Calculate MAE and RMSE**: Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) are computed by comparing the `actual` and `forecast` values.

```python
mae = mean_absolute_error(actual, forecast)
rmse = np.sqrt(mean_squared_error(actual, forecast))

print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)
# Output:
# Mean Absolute Error (MAE): 55.971131540899655
# Root Mean Squared Error (RMSE): 72.48977314828237
```

## 10. Visualization of Forecast

The model's performance is visualized by plotting the training data, actual test data, and forecasted values.

-   **Plot Results**: A graph displays the `Training Data`, `Actual Passengers`, and `Forecasted Passengers` to visually compare the model's predictions against the true values.

```python
plt.figure(figsize=(10,5))
plt.plot(df['Passengers'][:train_size], label='Training Data')
plt.plot(df['Passengers'][train_size:], label='Actual Passengers')
plt.plot(df['Passengers'][train_size:].index, forecast,
         label='Forecasted Passengers', color='red')

plt.title("ARIMA Forecast with Log Transformation")
plt.xlabel("Year")
plt.ylabel("Passengers")
plt.legend()
plt.grid()
plt.show()
```

## 11. Future Forecasting

The trained ARIMA model is used to predict passenger numbers for a specified period into the future, beyond the historical data.

-   **Forecast Future Steps**: The model forecasts `future_steps` (e.g., 12 months) ahead.
-   **Inverse Transform Future Forecasts**: The log-transformed future forecasts are exponentiated back to the original scale.
-   **Create Future DataFrame**: A new DataFrame `future_df` is created to store these future predictions with appropriate date indices.

```python
future_steps = 12

forecast_obj = model_fit.get_forecast(steps=future_steps)

log_future_forecast = forecast_obj.predicted_mean

future_forecast = np.exp(log_future_forecast)

future_index = pd.date_range(
    start=df.index[-1],
    periods=future_steps + 1,
    freq='ME'
)[1:]

future_df = pd.DataFrame(
    {'Forecasted Passengers': future_forecast.values},
    index=future_index
)

future_df
```

|           | Forecasted Passengers |
|:----------|----------------------:|
| 1961-01-31 |              467.652223 |
| 1961-02-28 |              410.185512 |
| 1961-03-31 |              369.102874 |
| 1961-04-30 |              335.612807 |
| 1961-05-31 |              326.212535 |
| 1961-06-30 |              328.899252 |
| 1961-07-31 |              351.564856 |
| 1961-08-31 |              380.423914 |
| 1961-09-30 |              417.358942 |
| 1961-10-31 |              444.558673 |
| 1961-11-30 |              462.036596 |
| 1961-12-31 |              458.090008 |
