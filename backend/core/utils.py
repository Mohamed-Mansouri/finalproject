"""Utility functions - Shared by all team members."""

import pickle
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from core.config import LOG_DIR


def save_model(model, filepath, task=None):
    """Save trained model to disk.

    Args:
        model: Trained model object
        filepath: Path to save model
        task: Task name (clf, reg, clust, reco) for logging

    Returns:
        filepath: Path where model was saved
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "wb") as f:
        pickle.dump(model, f)

    if task:
        log_message(f"✓ {task} model saved: {filepath.name}")

    return filepath


def load_model(filepath):
    """Load trained model from disk.

    Args:
        filepath: Path to model file

    Returns:
        Loaded model object
    """
    filepath = Path(filepath)

    with open(filepath, "rb") as f:
        model = pickle.load(f)

    return model


def save_metrics(metrics, filepath, task=None):
    """Save evaluation metrics to JSON.

    Args:
        metrics: Dict of metrics
        filepath: Path to save metrics
        task: Task name for logging

    Returns:
        filepath: Path where metrics were saved
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types to Python types for JSON serialization
    metrics_clean = {}
    for k, v in metrics.items():
        if isinstance(v, (np.integer, np.floating)):
            metrics_clean[k] = float(v)
        elif isinstance(v, np.ndarray):
            metrics_clean[k] = v.tolist()
        else:
            metrics_clean[k] = v

    with open(filepath, "w") as f:
        json.dump(metrics_clean, f, indent=2)

    if task:
        log_message(f"✓ {task} metrics saved: {filepath.name}")

    return filepath


def load_metrics(filepath):
    """Load evaluation metrics from JSON.

    Args:
        filepath: Path to metrics file

    Returns:
        Dict of metrics
    """
    filepath = Path(filepath)

    with open(filepath, "r") as f:
        metrics = json.load(f)

    return metrics


def save_dataframe(df, filepath, task=None):
    """Save DataFrame to CSV.

    Args:
        df: DataFrame to save
        filepath: Path to save dataframe
        task: Task name for logging

    Returns:
        filepath: Path where dataframe was saved
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(filepath, index=False)

    if task:
        log_message(f"✓ {task} dataframe saved: {filepath.name}")

    return filepath


def load_dataframe(filepath):
    """Load DataFrame from CSV.

    Args:
        filepath: Path to CSV file

    Returns:
        Loaded DataFrame
    """
    filepath = Path(filepath)
    return pd.read_csv(filepath)


def log_message(message, task=None):
    """Log message to file and print.

    Args:
        message: Message to log
        task: Task name (clf, reg, clust, reco)
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if task:
        log_file = LOG_DIR / f"{task}.log"
    else:
        log_file = LOG_DIR / "general.log"

    # Print to console
    print(message)

    # Write to log file
    with open(log_file, "a") as f:
        f.write(f"[{timestamp}] {message}\n")


def print_metrics(metrics, title=None, decimals=4):
    """Pretty print metrics.

    Args:
        metrics: Dict of metrics
        title: Section title
        decimals: Number of decimal places
    """
    if title:
        print(f"\n{title}")
        print("-" * 50)

    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"  {key}: {value:.{decimals}f}")
        else:
            print(f"  {key}: {value}")


def train_test_split_info(X_train, X_test, y_train, y_test, task=None):
    """Print train/test split information.

    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        task: Task name for logging
    """
    info = f"""
    Train/Test Split:
      Training set: {len(X_train):,} samples ({len(X_train)/(len(X_train)+len(X_test))*100:.1f}%)
      Test set: {len(X_test):,} samples ({len(X_test)/(len(X_train)+len(X_test))*100:.1f}%)
      Features: {X_train.shape[1]}
      Target classes: {y_train.nunique() if hasattr(y_train, 'nunique') else 1}
    """

    print(info)

    if task:
        log_message(info.strip(), task)


def compare_models(results_dict, metric_name="accuracy"):
    """Compare multiple models and print ranking.

    Args:
        results_dict: Dict with model names as keys, results as values
        metric_name: Which metric to rank by (accuracy, r2, f1, etc.)

    Returns:
        DataFrame with ranking
    """
    comparison = []

    for model_name, result in results_dict.items():
        if metric_name in result:
            comparison.append({
                "Model": model_name,
                metric_name: result[metric_name],
            })

    df = pd.DataFrame(comparison).sort_values(metric_name, ascending=False).reset_index(drop=True)

    print(f"\nModel Ranking ({metric_name}):")
    print("=" * 50)
    for idx, row in df.iterrows():
        medal = ["🥇", "🥈", "🥉"] if idx < 3 else ["  "]
        print(f"{medal[0] if idx < 3 else '  '} {idx+1}. {row['Model']}: {row[metric_name]:.4f}")

    return df


def create_experiment_dir(task_name):
    """Create experiment directory with timestamp.

    Args:
        task_name: Task name (clf, reg, clust, reco)

    Returns:
        Path to experiment directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = LOG_DIR / f"{task_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    return exp_dir


def print_section(title, width=70):
    """Print formatted section header.

    Args:
        title: Section title
        width: Line width
    """
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)
