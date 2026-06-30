import pandas as pd
import numpy as np
from scipy.fft import fft
from scipy.signal import medfilt
from sklearn.preprocessing import MinMaxScaler
import os

# --- Configuration ---
INPUT_FILE = "sensor_data_collecting.csv"
OUTPUT_FILE = "sensor_data_final_processed.csv"
WINDOW_SIZE = 10  # Window size for Rolling Std and FFT Energy
PRECISION = 10    # Maximum decimal places as requested

def process_ai_dataset(input_path):
    """
    Main pipeline to clean, engineer features, and normalize sensor data.
    """
    if not os.path.exists(input_path):
        print(f"ERROR: {input_path} not found.")
        return None

    # 1. Load Data
    df = pd.read_csv(input_path)
    print(f"[*] Loaded {len(df)} samples.")

    # 2. Basic Cleaning & Sorting
    # Ensure chronological order based on startup time
    df = df.sort_values(by='timestamp_ms').reset_index(drop=True)
    
    # Remove physical outliers (extreme sensor errors)
    # Temp range: -20 to 100C | Hum range: 0 to 100%
    df = df[(df['temperature'] >= -20) & (df['temperature'] <= 100)]
    df = df[(df['humidity'] >= 0) & (df['humidity'] <= 100)]

    # 3. Denoising (Median Filter)
    # Removes sharp "spikes" caused by electronic noise/interference
    print("[*] Applying Median Filter for noise reduction...")
    df['temp_smooth'] = medfilt(df['temperature'], kernel_size=3)
    df['hum_smooth'] = medfilt(df['humidity'], kernel_size=3)

    # 4. Feature Engineering: Gradients (Rate of Change)
    # Essential for 1D CNN to detect sudden environmental shifts
    print("[*] Calculating Gradients (Rate of Change)...")
    df['temp_gradient'] = df['temp_smooth'].diff().fillna(0)
    df['hum_gradient'] = df['hum_smooth'].diff().fillna(0)

    # 5. Feature Engineering: Rolling Standard Deviation
    # Detects instability or "flickering" before an event
    print(f"[*] Calculating Rolling Std Dev (Window={WINDOW_SIZE})...")
    df['temp_std'] = df['temp_smooth'].rolling(window=WINDOW_SIZE).std().fillna(0)
    df['hum_std'] = df['hum_smooth'].rolling(window=WINDOW_SIZE).std().fillna(0)

    # 6. Feature Engineering: FFT Spectral Energy
    # Extracts frequency domain features to separate noise from environmental signals
    def get_fft_energy(series):
        if len(series) < WINDOW_SIZE: return 0
        # Compute FFT and take the magnitude
        f_transform = fft(series.values)
        magnitudes = np.abs(f_transform)
        # Sum energy excluding the DC component (index 0)
        return np.sum(magnitudes[1:]) / len(magnitudes)

    print("[*] Performing Fast Fourier Transform (FFT) analysis...")
    df['temp_fft'] = df['temp_smooth'].rolling(window=WINDOW_SIZE).apply(get_fft_energy, raw=False).fillna(0)
    df['hum_fft'] = df['hum_smooth'].rolling(window=WINDOW_SIZE).apply(get_fft_energy, raw=False).fillna(0)

    # 7. Final Data Cleaning
    # Drop NaNs created by rolling windows and remove raw/metadata columns
    df = df.dropna().reset_index(drop=True)
    
    # Columns we want to keep for the AI model
    feature_cols = [
        'hour_sin', 'hour_cos', 'location_id',
        'temp_smooth', 'hum_smooth', 
        'temp_gradient', 'hum_gradient', 
        'temp_std', 'hum_std', 
        'temp_fft', 'hum_fft'
    ]
    
    # Target column
    label_col = ['label']

    # 8. Normalization (MinMaxScaler)
    # Scales all features to a range of [0, 1] to optimize Gradient Descent
    print("[*] Normalizing features with MinMaxScaler...")
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    # 9. Format Precision
    # Limit decimal places to 10 as per requirement
    df = df[feature_cols + label_col].round(PRECISION)

    return df

def main():
    final_df = process_ai_dataset(INPUT_FILE)
    
    if final_df is not None:
        final_df.to_csv(OUTPUT_FILE, index=False)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print("="*60)
        print(f"Final Shape    : {final_df.shape}")
        print(f"Output File    : {OUTPUT_FILE}")
        print(f"Max Precision  : {PRECISION} decimal places")
        print("-" * 60)
        print("Processed Columns (Input for 1D CNN):")
        for col in final_df.columns:
            print(f" - {col}")
        print("="*60)
        
        # Display sample
        print("\nProcessed Data Sample (Top 5):")
        print(final_df.head().to_string())

if __name__ == "__main__":
    main()