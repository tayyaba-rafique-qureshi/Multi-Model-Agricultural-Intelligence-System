# =============================================================================
# preprocessing.py  —  Phase 1: Data Engineering Layer
# Multi-Model Agricultural Intelligence System | Bahria University BSE-6A
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "Crop_recommendation.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FEATURE_COLS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"[OK] Dataset loaded  ->  {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def inspect_data(df):
    print("\n" + "="*60)
    print("DATA INSPECTION REPORT")
    print("="*60)
    print("\n[Column types]\n", df.dtypes)
    print("\n[Missing values]\n", df.isnull().sum())
    print("\n[Statistics]\n", df.describe())
    print(f"\n[Unique crops: {df['label'].nunique()}]")
    print(sorted(df['label'].unique()))
    print("="*60 + "\n")


def detect_outliers(df):
    print("[Outlier Report - IQR Method]")
    for col in FEATURE_COLS:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        n_out = ((df[col] < Q1-1.5*IQR) | (df[col] > Q3+1.5*IQR)).sum()
        print(f"  {col:12s} -> {n_out} outliers (range: {Q1-1.5*IQR:.2f} to {Q3+1.5*IQR:.2f})")
    print()


def encode_labels(y):
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))
    print(f"[OK] LabelEncoder: {len(le.classes_)} classes saved -> models/label_encoder.pkl")
    return y_encoded, le


def split_data(X, y_encoded):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded)
    print(f"[OK] Split: {X_train.shape[0]} train / {X_test.shape[0]} test")
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    print("[OK] StandardScaler saved -> models/scaler.pkl")
    return X_train_s, X_test_s, scaler


def plot_eda(df):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # Plot 1: crop distribution
    fig, ax = plt.subplots(figsize=(12, 5))
    df['label'].value_counts().sort_values().plot(kind='barh', ax=ax, color='steelblue')
    ax.set_title("Sample Count per Crop Class", fontsize=14, fontweight='bold')
    ax.set_xlabel("Number of Samples")
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "eda_crop_distribution.png"), dpi=150)
    plt.close(fig)
    print("[OK] Saved -> results/eda_crop_distribution.png")

    # Plot 2: correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[FEATURE_COLS].corr()
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(FEATURE_COLS))); ax.set_yticks(range(len(FEATURE_COLS)))
    ax.set_xticklabels(FEATURE_COLS, rotation=45, ha='right')
    ax.set_yticklabels(FEATURE_COLS)
    for i in range(len(FEATURE_COLS)):
        for j in range(len(FEATURE_COLS)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha='center', va='center', fontsize=8,
                    color='white' if abs(corr.iloc[i,j]) > 0.6 else 'black')
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "eda_correlation_matrix.png"), dpi=150)
    plt.close(fig)
    print("[OK] Saved -> results/eda_correlation_matrix.png")


def run_preprocessing():
    print("\n" + "="*60)
    print("  STARTING PREPROCESSING PIPELINE")
    print("="*60)

    df = load_data()
    inspect_data(df)
    detect_outliers(df)

    X = df[FEATURE_COLS].values
    y = df['label'].values

    y_encoded, le = encode_labels(y)
    X_train, X_test, y_train, y_test = split_data(X, y_encoded)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    plot_eda(df)

    print("\n[OK] Preprocessing complete — ready for model training\n")
    return X_train_s, X_test_s, y_train, y_test, le, FEATURE_COLS, df


if __name__ == "__main__":
    run_preprocessing()
