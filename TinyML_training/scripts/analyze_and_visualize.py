import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Configuration ---
INPUT_FILE = "../data/sensor_data_final_processed.csv"
PLOTS_DIR = "../plots/analysis_plots"

if not os.path.exists(PLOTS_DIR):
    os.makedirs(PLOTS_DIR)

def perform_automated_analysis(df):
    """
    Analyzes the dataset and prints actionable insights to the terminal.
    """
    print("\n" + "="*60)
    print("STATISTICAL DATA ANALYSIS REPORT")
    print("="*60)

    # 1. Label Distribution
    total = len(df)
    anomalies = df['label'].sum()
    anomaly_rate = (anomalies / total) * 100
    print(f"[*] Dataset Size: {total} samples")
    print(f"[*] Anomaly Rate: {anomaly_rate:.2f}% ({int(anomalies)} samples)")
    
    if anomaly_rate < 5:
        print("    [!] WARNING: Highly imbalanced data. Consider collecting more anomaly samples.")
    elif 10 <= anomaly_rate <= 40:
        print("    [OK] Balanced data: Ideal for AI training.")

    # 2. Correlation Analysis
    corr = df.corr()['label'].sort_values(ascending=False)
    print(f"\n[*] Top Features correlating with 'Label':")
    for col, val in corr.items():
        if col != 'label':
            print(f"    - {col:15}: {val:.4f}")

    # 3. Separability Analysis (Delta Medians)
    # Calculate difference in median for Gradient and Std to check separability
    normal_grad = df[df['label'] == 0]['temp_gradient'].median()
    anomaly_grad = df[df['label'] == 1]['temp_gradient'].median()
    diff = abs(anomaly_grad - normal_grad)
    
    print(f"\n[*] Feature Separability (Median Delta):")
    print(f"    - Temp Gradient Delta: {diff:.4f}")
    
    if diff > 0.2:
        print("    [OK] Strong separability detected for Gradient feature.")
    else:
        print("    [!] INFO: Gradient values are close. CNN will need deeper filters to distinguish.")

    print("="*60 + "\n")

def plot_visualizations(df):
    """
    Generate and save meaningful plots.
    """
    print("[*] Generating visualizations...")
    sns.set_theme(style="whitegrid")
    
    # Plot 1: Temperature Trend with Highlights
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x=df.index, y='temp_smooth', color='blue', alpha=0.6, label='Temp (Normalized)')
    anomalies = df[df['label'] == 1]
    for idx in anomalies.index:
        plt.axvspan(idx, idx+1, color='red', alpha=0.1)
    plt.title("Visual Check: Temperature vs Anomaly Labels")
    plt.savefig(f"{PLOTS_DIR}/01_temp_anomaly_trends.png")

    # Plot 2: Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='RdYlGn', fmt=".2f")
    plt.title("Feature Relationships")
    plt.savefig(f"{PLOTS_DIR}/02_feature_correlation.png")

    # Plot 3: Boxplot for separability
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='label', y='temp_gradient', palette="coolwarm")
    plt.title("Separability Check: Temperature Gradient")
    plt.savefig(f"{PLOTS_DIR}/03_distribution_analysis.png")

    # Plot 4: Cyclical Time Check
    plt.figure(figsize=(6, 6))
    plt.scatter(df['hour_sin'], df['hour_cos'], c=df.index, cmap='plasma', s=5)
    plt.title("Cyclical Time Integrity")
    plt.savefig(f"{PLOTS_DIR}/04_time_cycle_check.png")

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found.")
        return

    df = pd.read_csv(INPUT_FILE)
    
    # 1. Print Analysis to Terminal
    perform_automated_analysis(df)
    
    # 2. Create Plots
    plot_visualizations(df)
    
    print(f"DONE: All plots saved in '{PLOTS_DIR}/'.")

if __name__ == "__main__":
    main()