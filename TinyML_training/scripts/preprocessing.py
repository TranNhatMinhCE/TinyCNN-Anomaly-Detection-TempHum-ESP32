import pandas as pd
import numpy as np
import os

# --- Configuration ---
INPUT_FILE = "../data/sensor_data_collecting.csv"
OUTPUT_FILE = "../data/sensor_data_final_processed.csv"
HEADER_FILE = "norm_params.h"

WINDOW_FE = 10  # Window size for Rolling Std Dev and FFT Energy
WINDOW_AI = 20  # Sliding window size for 1D CNN input
FEATURE_COLS = [
    'hour_sin', 'hour_cos', 'location_id', 
    'temp_smooth', 'hum_smooth', 
    'temp_gradient', 'hum_gradient', 
    'temp_std', 'hum_std', 
    'temp_fft', 'hum_fft'
]

def manual_std_dev(data):
    """Calculates Standard Deviation using Bessel's correction (N-1)."""
    if len(data) < 2: return 0.0
    mean = sum(data) / len(data)
    variance = sum((x - mean) ** 2 for x in data) / (len(data) - 1)
    return np.sqrt(variance)

def manual_fft_energy(data):
    """
    Calculates Spectral Energy via DFT (Discrete Fourier Transform).
    Matches the C++ implementation for small N=10 windows.
    """
    n = len(data)
    if n == 0: return 0.0
    energy = 0.0
    for k in range(1, n): # Exclude DC component (index 0)
        real, imag = 0.0, 0.0
        for t in range(n):
            angle = 2 * np.pi * k * t / n
            real += data[t] * np.cos(angle)
            imag -= data[t] * np.sin(angle)
        energy += np.sqrt(real**2 + imag**2)
    return energy / n

def process_dataset(file_path):
    # 1. Load and Sort Data
    df = pd.read_csv(file_path)
    df = df.sort_values(by='timestamp_ms').reset_index(drop=True)
    print(f"[*] Processing {len(df)} raw samples...")

    processed_data = []

    # 2. Iterative Processing (Simulating ESP32 Buffer behavior)
    # We start from WINDOW_FE to have enough data for Std Dev and FFT
    for i in range(WINDOW_FE, len(df)):
        # Extract local buffers for temperature and humidity
        t_win = df['temperature'].iloc[i - WINDOW_FE + 1 : i + 1].values
        h_win = df['humidity'].iloc[i - WINDOW_FE + 1 : i + 1].values

        # Feature: Median Filter (Kernel 3) for smoothing
        # Note: In production, this matches get_median_3() in C++
        t_smooth = np.median(t_win[-3:])
        h_smooth = np.median(h_win[-3:])

        # Feature: Gradients (Current Smooth - Previous Smooth)
        if i > WINDOW_FE:
            t_prev_smooth = np.median(df['temperature'].iloc[i - WINDOW_FE : i].values[-3:])
            h_prev_smooth = np.median(df['humidity'].iloc[i - WINDOW_FE : i].values[-3:])
            t_grad = t_smooth - t_prev_smooth
            h_grad = h_smooth - h_prev_smooth
        else:
            t_grad, h_grad = 0.0, 0.0

        # Feature: Manual Std Dev and FFT Energy
        t_std = manual_std_dev(t_win)
        h_std = manual_std_dev(h_win)
        t_fft = manual_fft_energy(t_win)
        h_fft = manual_fft_energy(h_win)

        # Combine into a feature row
        new_row = {
            'hour_sin': df['hour_sin'].iloc[i],
            'hour_cos': df['hour_cos'].iloc[i],
            'location_id': df['location_id'].iloc[i],
            'temp_smooth': t_smooth,
            'hum_smooth': h_smooth,
            'temp_gradient': t_grad,
            'hum_gradient': h_grad,
            'temp_std': t_std,
            'hum_std': h_std,
            'temp_fft': t_fft,
            'hum_fft': h_fft,
            'label': df['label'].iloc[i]
        }
        processed_data.append(new_row)

    return pd.DataFrame(processed_data)

# --- Execute Pipeline ---
if __name__ == "__main__":
    # A. Generate engineered features
    final_df = process_dataset(INPUT_FILE)

    # B. Calculate MinMaxScaler parameters (Save for C++ Header)
    norm_params = {}
    print("\n[*] Normalizing features and exporting C++ parameters...")
    
    with open(HEADER_FILE, 'w') as f:
        f.write("// Auto-generated normalization parameters for ESP32-S3\n")
        f.write("#ifndef NORM_PARAMS_H\n#define NORM_PARAMS_H\n\n")
        
        min_list, max_list = [], []
        
        for col in FEATURE_COLS:
            c_min = final_df[col].min()
            c_max = final_df[col].max()
            norm_params[col] = (c_min, c_max)
            
            if c_max - c_min == 0:
                # If the column is constant (like location_id), set all to 0.0 or 0.5
                print(f"[!] Warning: Column '{col}' is constant. Setting to 0.0 to avoid division by zero.")
                final_df[col] = 0.0
            else:
                # Apply Normalization to the DataFrame
                final_df[col] = (final_df[col] - c_min) / (c_max - c_min)
            
            min_list.append(f"{c_min:.6f}f")
            max_list.append(f"{c_max:.6f}f")

        f.write(f"const float min_vals[11] = {{ {', '.join(min_list)} }};\n")
        f.write(f"const float max_vals[11] = {{ {', '.join(max_list)} }};\n\n")
        f.write("#endif\n")

    # C. Final check and Save
    final_df.to_csv(OUTPUT_FILE, index=False)
    print(f"[+] Preprocessing Complete!")
    print(f"[+] Saved processed data to: {OUTPUT_FILE}")
    print(f"[+] Saved C++ parameters to: {HEADER_FILE}")
    print(f"Final Dataset Shape: {final_df.shape}")