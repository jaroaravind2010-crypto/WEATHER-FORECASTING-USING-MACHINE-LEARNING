import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import joblib
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping


def main():
    print("1. Loading data...")

    file_path = "delhi_weather_datasets.csv"

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File '{file_path}' not found in the current directory.")

    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    print("2. Cleaning data...")

    if "datetime_utc" not in df.columns:
        raise KeyError("'datetime_utc' column not found in dataset.")

    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], errors="coerce")
    df = df.dropna(subset=["datetime_utc"])

    df.set_index("datetime_utc", inplace=True)
    df.sort_index(inplace=True)

    features = ["tempm", "rain", "hum", "wspdm"]
    feature_labels = [
        "Temperature (°C)",
        "Rain (mm)",
        "Humidity (%)",
        "Wind Speed (km/h)"
    ]

    for feature in features:
        if feature not in df.columns:
            raise KeyError(f"'{feature}' column not found in dataset.")

    data = df[features].copy()

    # Convert to numeric
    for col in features:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Fill missing values
    data = data.ffill().bfill()

    # Clip wind to never go below 0
    data["wspdm"] = data["wspdm"].clip(lower=0)

    if data.isnull().sum().sum() > 0:
        raise ValueError("Data still contains NaN values.")

    # ✅ Log Transform wind speed BEFORE scaling
    print("  ✓ Applying log transform to wind speed (np.log1p)...")
    data["wspdm"] = np.log1p(data["wspdm"])

    dataset = data.values
    timestamps = data.index

    print("3. Scaling data...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)

    # ✅ Save scaler
    joblib.dump(scaler, "scaler.pkl")
    print("  ✓ Scaler saved to 'scaler.pkl'")

    print("4. Creating sequences...")
    seq_length = 48
    forecast_horizon = 12

    X, y = [], []

    for i in range(len(scaled_data) - seq_length - forecast_horizon + 1):
        X.append(scaled_data[i:i + seq_length])
        y.append(scaled_data[i + seq_length: i + seq_length + forecast_horizon])

    X = np.array(X)
    y = np.array(y)

    if len(X) == 0:
        raise ValueError("Not enough data to create sequences.")

    train_size = int(len(X) * 0.8)

    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    num_features = X_train.shape[2]

    print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")
    print(f"Testing shapes:  X={X_test.shape}, y={y_test.shape}")

    # ══════════════════════════════════════════════════════════════
    # MAIN MULTIVARIATE MODEL
    # ══════════════════════════════════════════════════════════════
    print("5. Building Main LSTM Model...")

    model = Sequential([
        Input(shape=(seq_length, num_features)),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(128),
        Dropout(0.2),
        Dense(forecast_horizon * num_features),
        tf.keras.layers.Reshape((forecast_horizon, num_features))
    ])

    model.compile(optimizer="adam", loss="mean_squared_error")
    model.summary()

    print("6. Training Main Model...")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        batch_size=64,
        epochs=25,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )

    print("7. Evaluating Main Model...")
    loss = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss (MSE): {loss:.6f}")

    model_path = "lstm_multivariate_model.keras"
    model.save(model_path)
    print(f"  ✓ Main model saved to '{model_path}'")

    print("8. Generating predictions...")
    predictions = model.predict(X_test)

    predictions_2d = predictions.reshape(-1, num_features)
    y_test_2d = y_test.reshape(-1, num_features)

    predictions_inv = scaler.inverse_transform(predictions_2d).reshape(predictions.shape)
    y_test_inv      = scaler.inverse_transform(y_test_2d).reshape(y_test.shape)

    # Reverse log transform on wind column (index 3)
    predictions_actual = predictions_inv.copy()
    y_test_actual      = y_test_inv.copy()
    predictions_actual[:, :, 3] = np.expm1(predictions_inv[:, :, 3])
    y_test_actual[:, :, 3]      = np.expm1(y_test_inv[:, :, 3])

    # Clip wind negatives
    predictions_actual[:, :, 3] = np.maximum(predictions_actual[:, :, 3], 0)
    y_test_actual[:, :, 3]      = np.maximum(y_test_actual[:, :, 3], 0)

    # ─────────────────────────────────────────────
    # Plot 1: Training vs Validation Loss
    # ─────────────────────────────────────────────
    plt.figure(figsize=(10, 6))
    plt.plot(history.history["loss"],     label="Train Loss",      linewidth=2)
    plt.plot(history.history["val_loss"], label="Validation Loss", linewidth=2)
    plt.title("Training vs Validation Loss (12-Hour Horizon)", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("multivariate_training_loss.png", dpi=150)
    plt.close()
    print("  ✓ Saved: multivariate_training_loss.png")

    # ─────────────────────────────────────────────
    # Plot 2: Actual vs Predicted — Test Set
    # ─────────────────────────────────────────────
    plot_samples = min(500, len(y_test_actual))

    fig, axes = plt.subplots(4, 1, figsize=(16, 20))
    fig.suptitle(
        "Actual vs Predicted — 1st Hour of 12-Hour Forecast (Test Set)",
        fontsize=16, fontweight="bold"
    )

    for i in range(num_features):
        axes[i].plot(y_test_actual[:plot_samples, 0, i],
                     label="Actual",    color="#2196F3", alpha=0.85, linewidth=1.5)
        axes[i].plot(predictions_actual[:plot_samples, 0, i],
                     label="Predicted", color="#FF5722", alpha=0.85, linewidth=1.5, linestyle="--")
        axes[i].set_title(feature_labels[i], fontsize=12)
        axes[i].set_ylabel(feature_labels[i])
        axes[i].legend(loc="upper right")
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Test Sample Index")
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig("multivariate_predictions.png", dpi=150)
    plt.close()
    print("  ✓ Saved: multivariate_predictions.png")

    # ─────────────────────────────────────────────
    # Plot 3: Next 12 Hours — Future Prediction
    # ─────────────────────────────────────────────
    print("9. Generating NEXT 12-HOUR future prediction...")

    last_sequence       = scaled_data[-seq_length:]
    last_sequence_input = last_sequence[np.newaxis, ...]

    next_12_scaled    = model.predict(last_sequence_input)
    next_12_scaled_2d = next_12_scaled[0]
    next_12_inv       = scaler.inverse_transform(next_12_scaled_2d)

    # ✅ Reverse log transform on wind
    next_12_actual        = next_12_inv.copy()
    next_12_actual[:, 3]  = np.expm1(next_12_inv[:, 3])
    next_12_actual[:, 3]  = np.maximum(next_12_actual[:, 3], 0)

    last_timestamp    = timestamps[-1]
    future_timestamps = pd.date_range(
        start=last_timestamp + pd.Timedelta(hours=1),
        periods=forecast_horizon,
        freq="h"
    )

    # Context data — reverse log transform wind for plotting
    context_timestamps = timestamps[-seq_length:]
    context_inv        = scaler.inverse_transform(scaled_data[-seq_length:])
    context_actual     = context_inv.copy()
    context_actual[:, 3] = np.expm1(context_inv[:, 3])
    context_actual[:, 3] = np.maximum(context_actual[:, 3], 0)

    fig, axes = plt.subplots(4, 1, figsize=(16, 20))
    fig.suptitle(
        "Next 12-Hour Weather Forecast from Last Known Data",
        fontsize=16, fontweight="bold"
    )

    for i in range(num_features):
        axes[i].plot(context_timestamps, context_actual[:, i],
                     label="Historical (last 48 h)", color="#2196F3", linewidth=1.5, alpha=0.7)
        axes[i].plot(future_timestamps, next_12_actual[:, i],
                     label="Predicted (next 12 h)", color="#FF5722", linewidth=2,
                     linestyle="--", marker="o", markersize=5)
        axes[i].axvspan(future_timestamps[0], future_timestamps[-1], alpha=0.08, color="#FF5722")
        axes[i].set_title(feature_labels[i], fontsize=12)
        axes[i].set_ylabel(feature_labels[i])
        axes[i].legend(loc="upper left")
        axes[i].grid(True, alpha=0.3)
        axes[i].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
        axes[i].tick_params(axis="x", rotation=30)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig("next_12_hour_prediction.png", dpi=150)
    plt.close()
    print("  ✓ Saved: next_12_hour_prediction.png")

    # ─────────────────────────────────────────────
    # Print forecast table
    # ─────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("       NEXT 12-HOUR WEATHER FORECAST (Log Transform Fix)")
    print("=" * 65)
    print(f"  {'Hour':<22} {'Temp(°C)':>10} {'Rain(mm)':>10} {'Hum(%)':>8} {'Wind(km/h)':>12}")
    print("-" * 65)
    for idx, ts in enumerate(future_timestamps):
        row = next_12_actual[idx]
        print(f"  {str(ts):<22} {row[0]:>10.2f} {row[1]:>10.2f} {row[2]:>8.2f} {row[3]:>12.2f}")
    print("=" * 65)

    # ══════════════════════════════════════════════════════════════
    # SEPARATE WIND SPEED MODEL (also with log transform)
    # ══════════════════════════════════════════════════════════════
    print("\n10. Training Separate Wind Speed LSTM Model (Log Transform)...")

    # Wind only — already log transformed in data["wspdm"]
    wind_data = data[["wspdm"]].values.astype(float)

    wind_scaler = MinMaxScaler(feature_range=(0, 1))
    wind_scaled = wind_scaler.fit_transform(wind_data)
    joblib.dump(wind_scaler, "wind_scaler.pkl")
    print("  ✓ Wind scaler saved to 'wind_scaler.pkl'")

    X_wind, y_wind = [], []
    for i in range(len(wind_scaled) - seq_length - forecast_horizon + 1):
        X_wind.append(wind_scaled[i:i + seq_length])
        y_wind.append(wind_scaled[i + seq_length:i + seq_length + forecast_horizon, 0])

    X_wind = np.array(X_wind)
    y_wind = np.array(y_wind)

    X_wind_train = X_wind[:train_size]
    X_wind_test  = X_wind[train_size:]
    y_wind_train = y_wind[:train_size]
    y_wind_test  = y_wind[train_size:]

    print(f"  Wind Training shapes: X={X_wind_train.shape}, y={y_wind_train.shape}")

    wind_model = Sequential([
        Input(shape=(seq_length, 1)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(64),
        Dropout(0.2),
        Dense(forecast_horizon)
    ])

    wind_model.compile(optimizer="adam", loss="mean_squared_error")
    wind_model.summary()

    wind_early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    wind_history = wind_model.fit(
        X_wind_train,
        y_wind_train,
        batch_size=64,
        epochs=25,
        validation_split=0.1,
        callbacks=[wind_early_stop],
        verbose=1
    )

    wind_loss = wind_model.evaluate(X_wind_test, y_wind_test, verbose=0)
    print(f"  Wind Model Test Loss (MSE): {wind_loss:.6f}")

    wind_model.save("lstm_wind_model.keras")
    print("  ✓ Wind model saved to 'lstm_wind_model.keras'")

    # ─────────────────────────────────────────────
    # Plot 4: Wind Training Loss
    # ─────────────────────────────────────────────
    plt.figure(figsize=(10, 6))
    plt.plot(wind_history.history["loss"],     label="Train Loss",      linewidth=2, color="#2196F3")
    plt.plot(wind_history.history["val_loss"], label="Validation Loss", linewidth=2, color="#FF5722")
    plt.title("Wind Model — Training vs Validation Loss", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("wind_training_loss.png", dpi=150)
    plt.close()
    print("  ✓ Saved: wind_training_loss.png")

    # ─────────────────────────────────────────────
    # Next 12h Wind from dedicated model
    # ─────────────────────────────────────────────
    last_wind_seq    = wind_scaled[-seq_length:]
    last_wind_input  = last_wind_seq[np.newaxis, ...]
    next_wind_scaled = wind_model.predict(last_wind_input)[0]
    next_wind_log    = wind_scaler.inverse_transform(
        next_wind_scaled.reshape(-1, 1)
    ).flatten()

    # ✅ Reverse log transform
    next_wind_actual = np.expm1(next_wind_log)
    next_wind_actual = np.maximum(next_wind_actual, 0)

    # ─────────────────────────────────────────────
    # Plot 5: Wind Forecast
    # ─────────────────────────────────────────────
    plt.figure(figsize=(14, 5))
    plt.plot(context_timestamps, context_actual[:, 3],
             label="Historical Wind (last 48h)", color="#2196F3", linewidth=1.5, alpha=0.7)
    plt.plot(future_timestamps, next_wind_actual,
             label="Predicted Wind (next 12h) — Log Transform", color="#FF5722", linewidth=2,
             linestyle="--", marker="o", markersize=6)
    plt.axvspan(future_timestamps[0], future_timestamps[-1], alpha=0.08, color="#FF5722")
    plt.title("Wind Speed — Next 12-Hour Forecast (Dedicated Model + Log Transform)", fontsize=14)
    plt.xlabel("Time")
    plt.ylabel("Wind Speed (km/h)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("wind_forecast.png", dpi=150)
    plt.close()
    print("  ✓ Saved: wind_forecast.png")

    # ─────────────────────────────────────────────
    # Print Wind Forecast Table
    # ─────────────────────────────────────────────
    print("\n" + "=" * 45)
    print("   WIND FORECAST (Dedicated Model + Log Transform)")
    print("=" * 45)
    print(f"  {'Hour':<22} {'Wind(km/h)':>12}")
    print("-" * 45)
    for idx, ts in enumerate(future_timestamps):
        print(f"  {str(ts):<22} {next_wind_actual[idx]:>12.2f}")
    print("=" * 45)

    # ══════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ══════════════════════════════════════════════════════════════
    print("\n✅ All files saved:")
    print("   • lstm_multivariate_model.keras  ← main model")
    print("   • lstm_wind_model.keras          ← dedicated wind model")
    print("   • scaler.pkl                     ← main scaler (log transformed)")
    print("   • wind_scaler.pkl                ← wind scaler (log transformed)")
    print("   • multivariate_training_loss.png")
    print("   • multivariate_predictions.png")
    print("   • next_12_hour_prediction.png")
    print("   • wind_training_loss.png")
    print("   • wind_forecast.png")
    print("\n⚠️  NOTE: Both scalers now use log-transformed wind.")
    print("   Make sure app.py also applies np.expm1() after prediction!")


if __name__ == "__main__":
    main()