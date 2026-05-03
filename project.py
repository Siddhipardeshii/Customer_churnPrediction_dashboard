# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from prophet import Prophet
import logging
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

# LOAD DATA
df = pd.read_csv("final_time_series_dataset.csv")

# Convert date column
df['date'] = pd.to_datetime(df['date'])

# FUNCTION FOR FORECASTING
def run_forecasting(provider_name, forecast_days=7):

    print(f"\n================ {provider_name} =================")

    # Filter provider data
    data = df[df['provider'] == provider_name].copy()
    data = data.sort_values('date')

    # PLOT ORIGINAL TREND (SHOW + SAVE)
    plt.figure(figsize=(10,5))
    plt.plot(data['date'], data['strong_churn_count_smooth'], marker='o')
    plt.title(f"{provider_name} Churn Trend")
    plt.xlabel("Date")
    plt.ylabel("Churn (Smoothed)")
    plt.grid()
    plt.tight_layout()
    plt.savefig(f"{provider_name.lower()}_trend.png")
    plt.show()
    plt.close()

    # TRAIN-TEST SPLIT
    train_size = int(len(data) * 0.8)
    train = data[:train_size].copy()
    test = data[train_size:].copy()

    # BASELINE MODEL (Rolling Mean)
    rolling_mean = train['strong_churn_count_smooth'].rolling(window=3).mean().iloc[-1]
    test['baseline_forecast'] = rolling_mean

    # BASELINE EVALUATION
    mae_baseline = mean_absolute_error(test['strong_churn_count_smooth'], test['baseline_forecast'])
    rmse_baseline = np.sqrt(mean_squared_error(test['strong_churn_count_smooth'], test['baseline_forecast']))

    # PROPHET MODEL
    prophet_train = train[['date', 'strong_churn_count_smooth']]
    prophet_train.columns = ['ds', 'y']
    
    model = Prophet()
    model.fit(prophet_train)

    # Future prediction
    future = model.make_future_dataframe(periods=len(test) + forecast_days)
    forecast = model.predict(future)

    # PROPHET FORECAST PLOT (SHOW + SAVE)
    fig1 = model.plot(forecast)
    plt.title(f"{provider_name} Prophet Forecast")
    fig1.savefig(f"{provider_name.lower()}_prophet_forecast.png")
    plt.show()
    plt.close()

    # PROPHET COMPONENTS (SHOW + SAVE)
    fig2 = model.plot_components(forecast)
    fig2.savefig(f"{provider_name.lower()}_prophet_components.png")
    plt.show()
    plt.close()

    # TEST COMPARISON
    forecast_test = forecast[['ds', 'yhat']].iloc[-len(test):]
    test['prophet_forecast'] = forecast_test['yhat'].values

    # PROPHET EVALUATION
    mae_prophet = mean_absolute_error(test['strong_churn_count_smooth'], test['prophet_forecast'])
    rmse_prophet = np.sqrt(mean_squared_error(test['strong_churn_count_smooth'], test['prophet_forecast']))

    # ACTUAL VS FORECAST (SHOW + SAVE)
    plt.figure(figsize=(10,5))
    plt.plot(test['date'], test['strong_churn_count_smooth'], label='Actual', marker='o')
    plt.plot(test['date'], test['prophet_forecast'], label='Prophet Forecast', marker='o')
    plt.legend()
    plt.title(f"{provider_name} Actual vs Forecast")
    plt.grid()
    plt.tight_layout()
    plt.savefig(f"{provider_name.lower()}_actual_vs_forecast.png")
    plt.show()
    plt.close()

    # SAVE FILES
    test.to_csv(f"{provider_name.lower()}_forecast_test_comparison.csv", index=False)
    forecast[['ds','yhat','yhat_lower','yhat_upper']].to_csv(
        f"{provider_name.lower()}_future_forecast.csv", index=False
    )
    
    # BUSINESS INSIGHT
    start = test['prophet_forecast'].iloc[0]
    end = test['prophet_forecast'].iloc[-1]
    
    change = end - start
    
    # Dynamic threshold (10% of starting value)
    threshold = 0.1 * abs(start)
    
    # Determine trend
    if change > threshold:
        trend = "increasing"
    elif change < -threshold:
        trend = "decreasing"
    else:
        trend = "stable"
    
    # Print insight
    print(f"\nBusiness Insight for {provider_name}:")
    
    if trend == "increasing":
        print("Churn trend is increasing")
        print("High churn risk: Retention strategies needed")
    elif trend == "decreasing":
        print("Churn trend is decreasing")
        print("Good retention performance")
    else:
        print("Churn trend is stable")
        print("Stable customer behavior")

    # RETURN METRICS
    return {
        'Provider': provider_name,
        'Baseline MAE': mae_baseline,
        'Baseline RMSE': rmse_baseline,
        'Prophet MAE': mae_prophet,
        'Prophet RMSE': rmse_prophet
    }

if __name__ == "__main__":
    # RUN FOR ALL PROVIDERS
    results = []

    for provider in ['Airtel', 'Jio', 'Vi']:
        res = run_forecasting(provider)
        results.append(res)

    # MODEL COMPARISON
    results_df = pd.DataFrame(results)
    print("\nFinal Model Comparison:\n", results_df)

    # BAR CHART (SHOW + SAVE)
    results_df.set_index('Provider')[[
        'Baseline MAE','Prophet MAE',
        'Baseline RMSE','Prophet RMSE'
    ]].plot(kind='bar', figsize=(8,5))

    plt.title("Model Comparison (MAE and RMSE)")
    plt.ylabel("Error")
    plt.xticks(rotation=0)
    plt.grid()
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.show()
    plt.close()

    # SAVE METRICS
    results_df.to_csv("forecast_metrics.csv", index=False)

    print("\nALL FILES GENERATED SUCCESSFULLY")