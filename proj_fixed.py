# -*- coding: utf-8 -*-
"""
final_proj_enhanced_seq.py
Weather Forecasting with Enhanced LSTM (sequence input + recursive multi-step predictor)
Authored by: Manish Choudhary (refactored)
Notes: Sliding-window sequences (default window=6). Recursive forecasting updates lags/rolling features.
"""

import re
import pandas as pd
import numpy as np
from meteostat import Point, Hourly
from geopy.geocoders import Nominatim
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

# Matplotlib styling
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#f8f9fa',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 13,
})

# Terminal colors (optional)
ANSI_GREEN = '\033[92m'
ANSI_BLUE = '\033[94m'
ANSI_RED = '\033[91m'
ANSI_END = '\033[0m'


def get_location_coords(location_name, user_agent="weather_proj"):
    try:
        geolocator = Nominatim(user_agent=user_agent, timeout=10)
        location = geolocator.geocode(location_name)
        if location:
            return location.latitude, location.longitude, location.address
    except Exception:
        pass
    return None, None, None


def fetch_weather_data(location_name, hours_history=24 * 45):
    lat, lon, address = get_location_coords(location_name)
    if lat is None:
        return None, None

    point = Point(lat, lon)
    end = datetime.now()
    start = end - timedelta(hours=hours_history)
    df = Hourly(point, start, end).fetch().reset_index()

    expected_cols = ['time', 'temp', 'dwpt', 'rhum' , 'wspd', 'pres']
    present = [c for c in expected_cols if c in df.columns]
    missing = set(expected_cols) - set(present)
    if missing:
        print(f"Warning: Missing columns: {missing}")

    df = df[[c for c in expected_cols if c in df.columns]]
    df = df.interpolate().ffill().bfill()

    # Feature engineering (base)
    if 'temp' in df.columns and 'dwpt' in df.columns:
        df['temp_dwpt_spread'] = df['temp'] - df['dwpt']
    if 'temp' in df.columns:
        df['sat_vapor_pres'] = 6.112 * np.exp((17.67 * df['temp']) / (df['temp'] + 243.5))

    # Lags
    for lag in range(1, 7):
        for var in ['temp', 'dwpt', 'rhum' , 'wspd', 'pres']:
            if var in df.columns:
                df[f"{var}_lag{lag}"] = df[var].shift(lag)

    # Rolling stats
    for var in ['temp', 'dwpt', 'rhum' , 'wspd', 'pres']:
        if var in df.columns:
            df[f"{var}_rolling_mean_3"] = df[var].rolling(window=3).mean()
            df[f"{var}_rolling_std_3"] = df[var].rolling(window=3).std()
            df[f"{var}_rolling_max_6"] = df[var].rolling(window=6).max()
            df[f"{var}_rolling_min_6"] = df[var].rolling(window=6).min()

    # Rate of change
    for var in ['temp', 'dwpt', 'rhum', 'pres']:
        if var in df.columns:
            df[f"{var}_diff"] = df[var].diff()
            df[f"{var}_diff2"] = df[var].diff().diff()

    df = df.dropna()
    return df, address


def prepare_data_sequence(df, targets=None, hours_ahead=1, feature_cols_override=None):
    """
    Robust preparation for sequence modeling:
      - coerces feature/target columns to numeric
      - aligns targets with hours_ahead
      - drops rows with NaNs in targets (after coercion)
    Returns:
      X_scaled_full, y_scaled_full, scaler_X, scaler_y_list, feature_cols, targets
    """
    if targets is None:
        targets = ['temp', 'rhum', 'pres', 'wspd', 'dwpt']

    # keep only targets present in df
    targets = [t for t in targets if t in df.columns]

    # pick feature columns (exclude 'time' and targets) unless overridden
    if feature_cols_override is not None:
        feature_cols = feature_cols_override
    else:
        feature_cols = [c for c in df.columns if c not in ['time'] + targets]

    # --- Coerce features and targets to numeric, safely ---
    df_work = df.copy()

    # Coerce feature columns
    non_numeric_features = []
    for col in feature_cols:
        df_work[col] = pd.to_numeric(df_work[col], errors='coerce')
        if df_work[col].isna().any():
            non_numeric_features.append(col)

    # Coerce target columns
    non_numeric_targets = []
    for col in targets:
        df_work[col] = pd.to_numeric(df_work[col], errors='coerce')
        if df_work[col].isna().any():
            non_numeric_targets.append(col)

    if non_numeric_features:
        print(f"Note: coerced non-numeric feature columns to numeric (NaN introduced): {non_numeric_features}")
    if non_numeric_targets:
        print(f"Note: coerced non-numeric target columns to numeric (NaN introduced): {non_numeric_targets}")

    # Build aligned target dataframe (shifted)
    y_full_df = df_work[targets].shift(-hours_ahead)  # DataFrame, last rows will have NaNs

    # Create valid mask using pandas (works with mixed types)
    valid_mask = ~y_full_df.isna().any(axis=1)

    # Align features and targets using mask
    X_aligned_df = df_work.loc[valid_mask, feature_cols]
    y_aligned_df = y_full_df.loc[valid_mask, :]

    # Drop any remaining rows with NaN in feature columns (after coercion)
    both_valid_mask = ~X_aligned_df.isna().any(axis=1)
    X_aligned_df = X_aligned_df.loc[both_valid_mask, :]
    y_aligned_df = y_aligned_df.loc[both_valid_mask, :]

    if X_aligned_df.empty or y_aligned_df.empty:
        raise ValueError("No valid numeric rows remain after coercion/dropna. Check your feature/target columns.")

    # Convert to numpy arrays for scaling
    X_full = X_aligned_df.values  # (L, n_features)
    y_full = y_aligned_df.values  # (L, n_targets)

    # Scale features
    scaler_X = MinMaxScaler()
    X_scaled_full = scaler_X.fit_transform(X_full)

    # Scale each target separately
    scaler_y_list = []
    y_scaled_parts = []
    for i, target in enumerate(targets):
        y_col = y_full[:, i].reshape(-1, 1)
        scaler_var = MinMaxScaler()
        y_var_scaled = scaler_var.fit_transform(y_col)
        y_scaled_parts.append(y_var_scaled)
        scaler_y_list.append(('linear', scaler_var))

    y_scaled_full = np.hstack(y_scaled_parts)
    return X_scaled_full, y_scaled_full, scaler_X, scaler_y_list, feature_cols, targets


def create_sequences(X_scaled_full, y_scaled_full, window=6):
    """
    Build sliding-window sequences.
    X_scaled_full : (L, n_features)
    y_scaled_full : (L, n_targets)
    Returns:
      X_seq : (N, window, n_features)
      y_seq : (N, n_targets)
    where N = L - window + 1
    Each X_seq[i] = X_scaled_full[i : i+window]
    Each y_seq[i] = y_scaled_full[i + window - 1]
    """
    L = X_scaled_full.shape[0]
    if L < window + 1:
        raise ValueError(f"Not enough samples ({L}) for window={window}")
    X_seq = []
    y_seq = []
    for i in range(0, L - window + 1):
        X_seq.append(X_scaled_full[i:i + window])
        y_seq.append(y_scaled_full[i + window - 1])
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    return X_seq, y_seq


def build_lstm_enhanced(input_shape, n_targets):
    inputs = Input(shape=input_shape)
    x = Bidirectional(LSTM(128, return_sequences=True, activation='tanh'))(inputs)
    x = Dropout(0.3)(x)
    x = Bidirectional(LSTM(64, return_sequences=True, activation='tanh'))(x)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(32, return_sequences=False, activation='tanh'))(x)
    x = Dropout(0.2)(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(n_targets)(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='huber', metrics=['mae', 'mse'])
    return model


def train_lstm(X, y, epochs=150):
    # Accepts 2D (samples, features) or 3D (samples, timesteps, features)
    if X.ndim == 2:
        X = np.expand_dims(X, axis=1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = build_lstm_enhanced((X_train.shape[1], X_train.shape[2]), y.shape[1])

    early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7, verbose=1)

    history = model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=1,
                        validation_data=(X_test, y_test), callbacks=[early_stop, reduce_lr])

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(tabulate([["MAE", mae], ["RMSE", rmse]], headers=["Metric", "Value"]))
    return model, history, X_test, y_test, y_pred


def inverse_transform_scaled_preds(y_scaled, scaler_y_list):
    """Inverse transform scaled y array to absolute values"""
    parts = []
    for i, (tt, scaler) in enumerate(scaler_y_list):
        col_scaled = y_scaled[:, i].reshape(-1, 1)
        # All targets are treated as linear-scaled in this cleaned version
        parts.append(scaler.inverse_transform(col_scaled))
    return np.hstack(parts)


def predict_next_n_hours_seq(model, raw_df, scaler_X, scaler_y_list, feature_cols, targets, window=6, n_hours=3):
    """
    Recursive multi-step prediction using sliding-window buffer of raw_df rows.
    - raw_df: original dataframe with engineered features (must contain feature_cols)
    - scaler_X: scaler fitted on feature_cols used during training
    - scaler_y_list: list of scalers for targets (with linear markers)
    - feature_cols: list of features in same order used to train scaler_X
    - targets: list of targets (order corresponding to scaler_y_list)
    - window: number of past timesteps to use as input for each prediction
    Returns:
      future_preds_abs: ndarray shape (n_hours, n_targets) in original units
    """
    # Build a working buffer (DataFrame) of the last `window` raw rows (already with engineered columns)
    buffer = raw_df[feature_cols + targets].copy().iloc[-window:].reset_index(drop=True)
    # Ensure columns exist
    required_vars = ['temp', 'dwpt', 'rhum', 'pres', 'wspd']
    for var in required_vars:
        if var in raw_df.columns and var not in buffer.columns:
            buffer[var] = raw_df[var].iloc[-window:].values

    preds = []
    for step in range(n_hours):
        # Prepare feature matrix from buffer (last `window` rows)
        X_window_raw = buffer[feature_cols].values  # (window, n_features)
        X_window_scaled = scaler_X.transform(X_window_raw)  # scale each row
        X_input = X_window_scaled.reshape(1, X_window_scaled.shape[0], X_window_scaled.shape[1])  # (1, window, n_features)

        pred_scaled = model.predict(X_input, verbose=0)[0]  # (n_targets,)

        # inverse transform single step
        pred_abs = []
        for i, (tt, scaler) in enumerate(scaler_y_list):
            val_scaled = np.array([[pred_scaled[i]]])
            pred_abs.append(scaler.inverse_transform(val_scaled)[0, 0])
        preds.append(pred_abs)

        # Update buffer: append predicted raw target values as the newest row and drop oldest
        new_row = buffer.iloc[-1].copy()

        # Assign predicted target values to new_row
        for i, t in enumerate(targets):
            new_row[t] = pred_abs[i]

        # Recompute simple derived features for the new row
        if 'temp' in new_row.index and 'dwpt' in new_row.index:
            new_row['temp_dwpt_spread'] = new_row['temp'] - new_row['dwpt']
        if 'temp' in new_row.index:
            new_row['sat_vapor_pres'] = 6.112 * np.exp((17.67 * new_row['temp']) / (new_row['temp'] + 243.5))

        # Update lag columns for new_row based on previous buffer values
        for var in ['temp', 'dwpt', 'rhum' , 'wspd', 'pres']:
            # shift lag values down by 1
            for lag in range(6, 1, -1):
                prev_col = f"{var}_lag{lag-1}"
                cur_col = f"{var}_lag{lag}"
                if prev_col in buffer.columns and cur_col in buffer.columns:
                    new_row[cur_col] = buffer.iloc[-1][prev_col]
            # lag1 gets last observed value of var from buffer (which is buffer.iloc[-1][var])
            lag1 = f"{var}_lag1"
            if var in buffer.columns and lag1 in buffer.columns:
                new_row[lag1] = buffer.iloc[-1][var]

        # For rolling statistics and diffs we recompute using the buffer appended with new_row values
        temp_series = pd.concat([buffer['temp'], pd.Series([new_row.get('temp', np.nan)])], ignore_index=True)
        dwpt_series = pd.concat([buffer['dwpt'], pd.Series([new_row.get('dwpt', np.nan)])], ignore_index=True)
        rhum_series = pd.concat([buffer['rhum'], pd.Series([new_row.get('rhum', np.nan)])], ignore_index=True)
        pres_series = pd.concat([buffer['pres'], pd.Series([new_row.get('pres', np.nan)])], ignore_index=True)
        wspd_series = pd.concat([buffer['wspd'], pd.Series([new_row.get('wspd', np.nan)])], ignore_index=True)

        # Compute rolling features for the last element
        if 'temp_rolling_mean_3' in feature_cols:
            new_row['temp_rolling_mean_3'] = temp_series.rolling(window=3).mean().iloc[-1]
            new_row['temp_rolling_std_3'] = temp_series.rolling(window=3).std().iloc[-1]
            new_row['temp_rolling_max_6'] = temp_series.rolling(window=6).max().iloc[-1]
            new_row['temp_rolling_min_6'] = temp_series.rolling(window=6).min().iloc[-1]
        if 'dwpt_rolling_mean_3' in feature_cols:
            new_row['dwpt_rolling_mean_3'] = dwpt_series.rolling(window=3).mean().iloc[-1]
            new_row['dwpt_rolling_std_3'] = dwpt_series.rolling(window=3).std().iloc[-1]
            new_row['dwpt_rolling_max_6'] = dwpt_series.rolling(window=6).max().iloc[-1]
            new_row['dwpt_rolling_min_6'] = dwpt_series.rolling(window=6).min().iloc[-1]
        if 'rhum_rolling_mean_3' in feature_cols:
            new_row['rhum_rolling_mean_3'] = rhum_series.rolling(window=3).mean().iloc[-1]
            new_row['rhum_rolling_std_3'] = rhum_series.rolling(window=3).std().iloc[-1]
            new_row['rhum_rolling_max_6'] = rhum_series.rolling(window=6).max().iloc[-1]
            new_row['rhum_rolling_min_6'] = rhum_series.rolling(window=6).min().iloc[-1]
        if 'pres_rolling_mean_3' in feature_cols:
            new_row['pres_rolling_mean_3'] = pres_series.rolling(window=3).mean().iloc[-1]
            new_row['pres_rolling_std_3'] = pres_series.rolling(window=3).std().iloc[-1]
            new_row['pres_rolling_max_6'] = pres_series.rolling(window=6).max().iloc[-1]
            new_row['pres_rolling_min_6'] = pres_series.rolling(window=6).min().iloc[-1]
        if 'wspd_rolling_mean_3' in feature_cols:
            new_row['wspd_rolling_mean_3'] = wspd_series.rolling(window=3).mean().iloc[-1]
            new_row['wspd_rolling_std_3'] = wspd_series.rolling(window=3).std().iloc[-1]
            new_row['wspd_rolling_max_6'] = wspd_series.rolling(window=6).max().iloc[-1]
            new_row['wspd_rolling_min_6'] = wspd_series.rolling(window=6).min().iloc[-1]

        # diffs
        if 'temp_diff' in feature_cols:
            new_row['temp_diff'] = temp_series.diff().iloc[-1]
            new_row['temp_diff2'] = temp_series.diff().diff().iloc[-1]
        if 'dwpt_diff' in feature_cols:
            new_row['dwpt_diff'] = dwpt_series.diff().iloc[-1]
            new_row['dwpt_diff2'] = dwpt_series.diff().diff().iloc[-1]
        if 'rhum_diff' in feature_cols:
            new_row['rhum_diff'] = rhum_series.diff().iloc[-1]
            new_row['rhum_diff2'] = rhum_series.diff().diff().iloc[-1]
        if 'pres_diff' in feature_cols:
            new_row['pres_diff'] = pres_series.diff().iloc[-1]
            new_row['pres_diff2'] = pres_series.diff().diff().iloc[-1]

        # Append new_row and drop the first row to keep buffer size stable
        buffer = pd.concat([buffer.iloc[1:].reset_index(drop=True), pd.DataFrame([new_row]).reset_index(drop=True)], ignore_index=True)

    future_preds_abs = np.array(preds)
    return future_preds_abs


# -----------------------
# Visualization helpers
# -----------------------


def plot_training_history(history, targets=None):
    hist = history.history
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(hist.get('loss', []), label='train_loss')
    axes[0].plot(hist.get('val_loss', []), label='val_loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    if 'mae' in hist:
        axes[1].plot(hist.get('mae', []), label='train_mae')
        axes[1].plot(hist.get('val_mae', []), label='val_mae')
        axes[1].set_title('MAE')
        axes[1].legend()
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_results(y_test_abs, y_pred_abs, targets):
    n = min(200, len(y_test_abs))
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 3 * len(targets)))
    if len(targets) == 1:
        axes = [axes]
    for i, t in enumerate(targets):
        axes[i].plot(y_test_abs[:n, i], label='actual', linewidth=1)
        axes[i].plot(y_pred_abs[:n, i], label='predicted', linewidth=1)
        axes[i].set_title(f"{t.upper()} - Actual vs Predicted (first {n} samples)")
        axes[i].legend()
    plt.tight_layout()
    plt.savefig('results_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_error_analysis(y_test_abs, y_pred_abs, targets):
    fig = plt.figure(figsize=(14, 6))
    n_targets = len(targets)
    for i, t in enumerate(targets):
        ax1 = fig.add_subplot(2, n_targets, i + 1)
        errors = y_test_abs[:, i] - y_pred_abs[:, i]
        ax1.hist(errors, bins=30)
        ax1.set_title(f"{t.upper()} Error Histogram")
        ax2 = fig.add_subplot(2, n_targets, n_targets + i + 1)
        ax2.scatter(y_test_abs[:, i], errors, s=6)
        ax2.set_title(f"{t.upper()} Error vs Actual")
        ax2.set_xlabel('Actual')
        ax2.set_ylabel('Error')
    plt.tight_layout()
    plt.savefig('error_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_extended_forecast(y_test_abs, y_pred_abs, future_preds_abs, targets):
    n_test = len(y_test_abs)
    n_future = len(future_preds_abs)
    fig, axes = plt.subplots(len(targets), 1, figsize=(14, 3 * len(targets)))
    if len(targets) == 1:
        axes = [axes]
    for i, t in enumerate(targets):
        axes[i].plot(np.arange(n_test), y_test_abs[:, i], label='actual', linewidth=1)
        axes[i].plot(np.arange(n_test), y_pred_abs[:, i], label='predicted', linewidth=1)
        if n_future > 0:
            axes[i].plot(np.arange(n_test, n_test + n_future), future_preds_abs[:, i], label='forecast', linewidth=1, linestyle='--')
        axes[i].set_title(f"{t.upper()} - Extended Forecast")
        axes[i].legend()
    plt.tight_layout()
    plt.savefig('extended_forecast.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_multi_variable_comparison(y_test_abs, y_pred_abs, future_preds_abs, targets):
    n_test = len(y_test_abs)
    n_future = len(future_preds_abs)
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    target_positions = {
        'temp': (0, 0), 'dwpt': (0, 1), 'rhum': (0, 2),
        'pres': (1, 0), 'wspd': (1, 1)
    }
    for target in targets:
        if target not in target_positions:
            continue
        row, col = target_positions[target]
        ax = fig.add_subplot(gs[row, col])
        i = targets.index(target)
        test_time = np.arange(n_test)
        ax.plot(test_time, y_test_abs[:, i], label='Actual', linewidth=1.5)
        ax.plot(test_time, y_pred_abs[:, i], label='Predicted', linewidth=1.5)
        if n_future > 0:
            forecast_time = np.arange(n_test, n_test + n_future)
            ax.plot(forecast_time, future_preds_abs[:, i], label='Forecast', linewidth=2, linestyle='--')
            ax.axvline(x=n_test - 0.5, color='red', linestyle=':', linewidth=1.0, alpha=0.7)
        ax.set_title(f'{target.upper()}')
        ax.set_xlabel('Time (hours)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('Comprehensive Weather Forecast Dashboard', fontsize=18, fontweight='bold', y=0.98)
    ax_summary = fig.add_subplot(gs[2, :])
    ax_summary.axis('off')
    summary_lines = []
    for i, target in enumerate(targets):
        mae = mean_absolute_error(y_test_abs[:, i], y_pred_abs[:, i])
        rmse = np.sqrt(mean_squared_error(y_test_abs[:, i], y_pred_abs[:, i]))
        summary_lines.append(f"{target.upper():8s} | MAE: {mae:8.3f} | RMSE: {rmse:8.3f}")
    summary_text = "MODEL PERFORMANCE SUMMARY\n" + "=" * 80 + "\n\n" + "\n".join(summary_lines)
    ax_summary.text(0.5, 0.5, summary_text, transform=ax_summary.transAxes, fontsize=11,
                    verticalalignment='center', horizontalalignment='center', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    plt.savefig('comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()


def print_forecast_table(future_preds_abs, targets, hours_ahead):
    print("\n" + "=" * 80)
    print(f"  WEATHER FORECAST - Next {hours_ahead} Hours")
    print("=" * 80 + "\n")
    table_data = []
    current_time = datetime.now()
    for step, pred in enumerate(future_preds_abs):
        forecast_time = current_time + timedelta(hours=step + 1)
        time_str = forecast_time.strftime("%Y-%m-%d %H:%M")
        row = [f"Hour +{step + 1}", time_str]
        for i, target in enumerate(targets):
            if target == 'temp':
                row.append(f"{pred[i]:.1f} °C")
            elif target == 'rhum':
                row.append(f"{pred[i]:.1f} %")
            elif target == 'pres':
                row.append(f"{pred[i]:.1f} hPa")
            elif target == 'wspd':
                row.append(f"{pred[i]:.1f} km/h")
            elif target == 'dwpt':
                row.append(f"{pred[i]:.1f} °C")
            else:
                row.append(f"{pred[i]:.2f}")
        table_data.append(row)
    headers = ["Step", "Time"] + [t.upper() for t in targets]
    print(tabulate(table_data, headers=headers, tablefmt='grid', stralign='center', numalign='center'))
    print("\nNote: Forecasts are model predictions - use with caution.\n")


# =====================================================================
# CLI functions & pipeline
# =====================================================================

def print_help():
    print("=" * 80)
    print("  WEATHER FORECAST CLI TOOL - USAGE")
    print("=" * 80)
    print("\nCommands:")
    print("  city <name>       - Set city (e.g., 'city Delhi')")
    print("  hours <number>    - Set forecast hours (e.g., 'hours 5')")
    print("  window <number>   - Set past-hours window for sequences (e.g., 'window 6')")
    print("  run               - Run forecast with current settings")
    print("  help / ?          - Show this help")
    print("  restart           - Restart session")
    print("  exit              - Quit session")
    print("=" * 80 + "\n")


def is_valid_city(city):
    return bool(re.match(r'^[A-Za-z\s\-\.,]+$', city) and len(city.strip()) > 1)


def is_valid_hours(h):
    try:
        v = int(h)
        return v > 0 and v <= 72
    except Exception:
        return False


def summarize(city, hours_ahead, window):
    print("\n" + "=" * 80)
    print("  SESSION SUMMARY")
    print("=" * 80)
    print(f"  Forecast City        : {city}")
    print(f"  Forecast Hours Ahead : {hours_ahead}")
    print(f"  Sequence Window (hrs): {window}")
    print("=" * 80 + "\n")


def run_pipeline(city, hours_ahead, window):
    try:
        hours_history = max(24 * 45, window * 10)
        print(f"\nFetching weather data for {city} (last {hours_history} hours)...")

        df, address = fetch_weather_data(city, hours_history)
        if df is None or df.empty:
            print("Location or data not found. Try another city.")
            return

        print(f"Data fetched from: {address}")
        sample_cols = [c for c in ['temp', 'dwpt', 'rhum' , 'wspd', 'pres'] if c in df.columns]
        print("\nSample Data (last 5 rows):")
        print(df[sample_cols].tail())

        targets = ['temp', 'rhum', 'pres', 'wspd', 'dwpt']

        print("\nPreparing data for sequence modeling...")
        try:
            X_scaled_full, y_scaled_full, scaler_X, scaler_y_list, feature_cols, targets = prepare_data_sequence(df, targets=targets, hours_ahead=hours_ahead)
            print(f"Aligned data: {X_scaled_full.shape[0]} rows, {X_scaled_full.shape[1]} features")
        except Exception as exc:
            print(f"Data preparation error: {exc}")
            return

        print("\nBuilding sliding-window sequences...")
        try:
            X_seq, y_seq = create_sequences(X_scaled_full, y_scaled_full, window=window)
            print(f"Sequence data: {X_seq.shape[0]} samples, window={window}, features={X_seq.shape[2]}, targets={y_seq.shape[1]}")
        except Exception as exc:
            print(f"Sequence creation error: {exc}")
            return

        print("\nTraining Enhanced LSTM model...")
        model, history, X_test, y_test, y_pred = train_lstm(X_seq, y_seq, epochs=150)

        print("\nVisualizing training history...")
        plot_training_history(history, targets)

        print("\nInverse transforming predictions...")
        y_pred_abs = inverse_transform_scaled_preds(y_pred, scaler_y_list)
        y_test_abs = inverse_transform_scaled_preds(y_test, scaler_y_list)

        print("\nGenerating performance plots...")
        plot_results(y_test_abs, y_pred_abs, targets)

        print("\nAnalyzing prediction errors...")
        plot_error_analysis(y_test_abs, y_pred_abs, targets)

        n_future = int(hours_ahead)
        print(f"\nPredicting next {n_future} hours (recursive sequence predictor)...")
        future_preds_abs = predict_next_n_hours_seq(model, df, scaler_X, scaler_y_list, feature_cols, targets, window=window, n_hours=n_future)

        print("\nCreating extended forecast visualization...")
        plot_extended_forecast(y_test_abs, y_pred_abs, future_preds_abs, targets)

        print("\nGenerating comprehensive dashboard...")
        plot_multi_variable_comparison(y_test_abs, y_pred_abs, future_preds_abs, targets)

        print_forecast_table(future_preds_abs, targets, n_future)

        print("\n" + "=" * 80)
        print("  ALL VISUALIZATIONS SAVED SUCCESSFULLY.")
        print("=" * 80 + "\n")

    except KeyboardInterrupt:
        print("\nRun cancelled by user.")
    except Exception as e:
        print(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()


def cli_loop():
    city, hours = "Delhi", "3"
    window = 6  # default window

    print("\n" + "=" * 80)
    print("  WEATHER FORECAST CLI - ENHANCED LSTM (SEQUENCE)")
    print("=" * 80)
    print("\nDirected by: Dr. Nitai C. Maji")
    print("Developed by: Manish Choudhary")
    print("\nType 'help' or '?' for instructions.\n")

    while True:
        try:
            inp = input("forecast> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession exited. Goodbye!")
            break

        if not inp:
            continue

        parts = inp.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ['help', '?']:
            print_help()

        elif cmd == 'exit':
            print("Session exited. Goodbye!")
            break

        elif cmd == 'restart':
            city, hours, window = "Delhi", "3", 6
            print("Session restarted.")

        elif cmd == 'city':
            if args and is_valid_city(' '.join(args)):
                city = ' '.join(args)
                print(f"City set to: {city}")
            else:
                print("Invalid or missing city name. Use letters, spaces, hyphens only.")

        elif cmd == 'hours':
            if args and is_valid_hours(args[0]):
                hours = args[0]
                print(f"Forecast hours set to: {hours}")
            else:
                print("Invalid hours. Provide a number between 1-72.")

        elif cmd == 'window':
            try:
                w = int(args[0])
                if w >= 1 and w <= 72:
                    window = w
                    print(f"Sequence window set to: {window}")
                else:
                    print("Window must be between 1 and 72.")
            except Exception:
                print("Invalid window value. Provide an integer.")

        elif cmd == 'run':
            summarize(city, hours, window)
            run_pipeline(city, int(hours), window)

        else:
            print(f"Unknown command '{cmd}'. Type 'help' for guidance.")


if __name__ == "__main__":
    cli_loop()
