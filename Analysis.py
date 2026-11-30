import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# STAGE 1 & 2: LOAD, VALIDATE, ALIGN & ENGINEER FEATURES
# ==============================================================================
weather = pd.read_csv('bhubaneswar_weather_300_daily_records_estimates.csv')
solar = pd.read_csv('solar_pv_clean_daily_2024.csv')

# Verify zero missing values
assert weather.isnull().sum().sum() == 0, "Missing values found in weather dataset"
assert solar.isnull().sum().sum() == 0, "Missing values found in solar dataset"

weather['date_dt'] = pd.to_datetime(weather['date'])
solar['date_dt'] = pd.to_datetime(solar['date'])

# Align 2026 weather with 2024 seasonal solar PV records via Month-Day (MM-DD)
weather['mm_dd'] = weather['date_dt'].dt.strftime('%m-%d')
solar['mm_dd'] = solar['date_dt'].dt.strftime('%m-%d')

df = pd.merge(weather, solar, on='mm_dd', suffixes=('_weather', '_solar'))
df = df.sort_values('date_dt_weather').reset_index(drop=True)

# Cyclical seasonal features + weekend indicator
doy = df['date_dt_weather'].dt.dayofyear
df['sin_doy'] = np.sin(2 * np.pi * doy / 365.25)
df['cos_doy'] = np.cos(2 * np.pi * doy / 365.25)
df['day_of_week'] = df['date_dt_weather'].dt.dayofweek
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

# Historical lagged solar readings (as recommended in Guide Section 7)
df['prev_day_pv_kw'] = df['pv_generation_kw'].shift(1)
df['prev_day_irradiance'] = df['solar_irradiance_wm2'].shift(1)
df['rolling_3d_pv_kw'] = df['pv_generation_kw'].shift(1).rolling(3).mean()

# Simulated Building Demand (load_kw) for a ~5 kW rooftop cluster in Bhubaneswar
np.random.seed(42)
df['load_kw'] = np.round(
    3.10
    + 0.14 * np.maximum(0, df['temperature_c'] - 25.0)
    + 0.012 * np.maximum(0, df['humidity_pct'] - 60.0)
    - 0.25 * df['is_weekend']
    + np.random.normal(0, 0.15, size=len(df)),
    3
)
df['prev_day_load_kw'] = df['load_kw'].shift(1)

# Drop first 3 rows with NaN lag values -> 297 clean rows (2026-02-07 to 2026-11-30)
df_model = df.dropna().reset_index(drop=True)

# Chronological 80/20 Train-Test Split (test on unseen future period)
split_idx = int(len(df_model) * 0.80)
train_df = df_model.iloc[:split_idx].copy()
test_df = df_model.iloc[split_idx:].copy()

# ==============================================================================
# STAGE 3: TRAIN & EVALUATE RANDOM FOREST REGRESSORS (MODEL 1 & MODEL 2)
# ==============================================================================
solar_features = [
    'solar_irradiance_wm2', 'temperature_c', 'humidity_pct',
    'wind_speed_kmh', 'rainfall_mm', 'pressure_hpa',
    'sin_doy', 'cos_doy',
    'prev_day_pv_kw', 'prev_day_irradiance', 'rolling_3d_pv_kw'
]

demand_features = [
    'temperature_c', 'humidity_pct', 'wind_speed_kmh',
    'rainfall_mm', 'is_weekend', 'prev_day_load_kw'
]

# Model 1: Solar Generation Forecast
rf_solar = RandomForestRegressor(
    n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42
)
rf_solar.fit(train_df[solar_features], train_df['pv_generation_kw'])
test_df['pred_pv_kw'] = rf_solar.predict(test_df[solar_features])

# Model 2: Building Demand Forecast
rf_demand = RandomForestRegressor(
    n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42
)
rf_demand.fit(train_df[demand_features], train_df['load_kw'])
test_df['pred_load_kw'] = rf_demand.predict(test_df[demand_features])

def evaluate(y_true, y_pred):
    return {
        'MAE (kW)': round(mean_absolute_error(y_true, y_pred), 4),
        'RMSE (kW)': round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        'R2': round(r2_score(y_true, y_pred), 4)
    }

print("Model 1 (Solar) Baseline:", evaluate(test_df['pv_generation_kw'], test_df['prev_day_pv_kw']))
print("Model 1 (Solar) RF Model:", evaluate(test_df['pv_generation_kw'], test_df['pred_pv_kw']))
print("Model 2 (Demand) Baseline:", evaluate(test_df['load_kw'], test_df['prev_day_load_kw']))
print("Model 2 (Demand) RF Model:", evaluate(test_df['load_kw'], test_df['pred_load_kw']))

# ==============================================================================
# STAGE 4 & 5: NET GRID INJECTION & VARIABILITY ADVISORY ALERTS
# ==============================================================================
ALERT_THRESHOLD_KW = 0.75

test_df['pred_net_kw'] = test_df['pred_pv_kw'] - test_df['pred_load_kw']
test_df['grid_status'] = np.where(
    test_df['pred_net_kw'] > 0.15, 'EXPORT (Surplus)',
    np.where(test_df['pred_net_kw'] < -0.15, 'IMPORT (Shortfall)', 'BALANCED')
)
test_df['net_swing_kw'] = test_df['pred_net_kw'].diff().abs().fillna(0)
test_df['advisory_alert'] = test_df['net_swing_kw'] > ALERT_THRESHOLD_KW

# ==============================================================================
# OUT-OF-SAMPLE NEXT-DAY PREDICTION (2026-12-01)
# ==============================================================================
last_row = df_model.iloc[-1]
dec1_solar = solar[solar['mm_dd'] == '12-01'].iloc[0]
next_date = pd.to_datetime('2026-12-01')
next_doy = next_date.dayofyear

X_next_solar = pd.DataFrame([{
    'solar_irradiance_wm2': dec1_solar['solar_irradiance_wm2'],
    'temperature_c': last_row['temperature_c'],
    'humidity_pct': last_row['humidity_pct'],
    'wind_speed_kmh': last_row['wind_speed_kmh'],
    'rainfall_mm': last_row['rainfall_mm'],
    'pressure_hpa': last_row['pressure_hpa'],
    'sin_doy': np.sin(2 * np.pi * next_doy / 365.25),
    'cos_doy': np.cos(2 * np.pi * next_doy / 365.25),
    'prev_day_pv_kw': last_row['pv_generation_kw'],
    'prev_day_irradiance': last_row['solar_irradiance_wm2'],
    'rolling_3d_pv_kw': df_model['pv_generation_kw'].tail(3).mean()
}])

X_next_demand = pd.DataFrame([{
    'temperature_c': last_row['temperature_c'],
    'humidity_pct': last_row['humidity_pct'],
    'wind_speed_kmh': last_row['wind_speed_kmh'],
    'rainfall_mm': last_row['rainfall_mm'],
    'is_weekend': int(next_date.dayofweek >= 5),
    'prev_day_load_kw': last_row['load_kw']
}])

next_pv_pred = rf_solar.predict(X_next_solar)[0]
next_load_pred = rf_demand.predict(X_next_demand)[0]
next_net_pred = next_pv_pred - next_load_pred
prev_net_actual = last_row['pv_generation_kw'] - last_row['load_kw']
next_swing = abs(next_net_pred - prev_net_actual)

print(f"\nNext-Day Forecast (2026-12-01):")
print(f"Predicted Solar Generation:   {next_pv_pred:.3f} kW")
print(f"Predicted Building Demand:    {next_load_pred:.3f} kW")
print(f"Estimated Net Grid Injection: {next_net_pred:+.3f} kW")
print(f"Advisory Alert Status:        {'HIGH VARIABILITY ALERT' if next_swing > ALERT_THRESHOLD_KW else 'NORMAL (No Alert)'}")
