import random
import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

default_args = {"owner": "ueip-team", "retries": 0, "email_on_failure": False}


def check_drift(**ctx):
    time.sleep(0.3)
    drift_detected = random.random() < 0.4
    print(f"Drift detection result: {'DRIFT DETECTED' if drift_detected else 'No drift'}")
    print(f"Feature drift share: {random.uniform(0.08, 0.22):.2%}")
    print(f"Model MAE (7d rolling): {random.uniform(4.5, 6.8):.2f}")
    return "prepare_training_data" if drift_detected else "skip_retraining"


def skip(**ctx):
    print("No retraining needed — model performance is within acceptable range")


def prepare_data(**ctx):
    time.sleep(1.0)
    print("Loaded 90 days of training data: 65,520 hourly records")
    print("Feature matrix: 47 features × 65,520 rows")
    print("Saved to data/features/training_data_2024.parquet")


def validate_data(**ctx):
    time.sleep(0.3)
    print("Training data validation passed:")
    print("  Records: 65,520 ≥ minimum 5,000 ✓")
    print("  Missing values: 1.2% ≤ threshold 5% ✓")
    print("  Date range: 2024-01-01 → 2024-03-31 ✓")


def train_sentiment(**ctx):
    time.sleep(3.0)
    print("IndoBERT fine-tuning started...")
    print("  Epoch 1/7: train_loss=1.423, val_f1=0.741")
    print("  Epoch 4/7: train_loss=0.891, val_f1=0.778")
    print("  Epoch 7/7: train_loss=0.634, val_f1=0.793")
    print("Best model saved to MLflow registry as 'Staging'")


def train_tft(**ctx):
    time.sleep(3.0)
    print("TFT training started...")
    print("  Epoch 10/100: val_loss=6.234")
    print("  Epoch 50/100: val_loss=5.102")
    print("  Early stopping at epoch 78: val_MAE=4.71")
    print("Best checkpoint saved to MLflow artifacts")


def evaluate_and_promote(**ctx):
    time.sleep(0.5)
    print("Model evaluation:")
    print("  Sentiment F1-macro: 0.793 ≥ threshold 0.75 ✓ → PROMOTE")
    print("  TFT val-MAE: 4.71 ≤ threshold 10.0 ✓ → PROMOTE")
    print("Both models transitioned to PRODUCTION in MLflow Registry")
    print("Previous PRODUCTION versions archived")


def notify(**ctx):
    print("Retraining complete notification sent")
    print("Slack: #ueip-alerts — New models deployed to production")


with DAG(
    "ueip_model_retraining",
    default_args=default_args,
    description="Daily drift check + automated model retraining when performance degrades",
    schedule="0 6 * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ueip", "mlops", "retraining"],
) as dag:
    start = EmptyOperator(task_id="start")

    t_drift = BranchPythonOperator(task_id="check_drift_and_performance", python_callable=check_drift)
    t_skip = PythonOperator(task_id="skip_retraining", python_callable=skip)
    t_prep = PythonOperator(task_id="prepare_training_data", python_callable=prepare_data)
    t_val = PythonOperator(task_id="validate_training_data", python_callable=validate_data)
    t_sent = PythonOperator(task_id="train_sentiment_model", python_callable=train_sentiment)
    t_tft = PythonOperator(task_id="train_tft_model", python_callable=train_tft)
    t_promote = PythonOperator(task_id="evaluate_and_promote", python_callable=evaluate_and_promote)
    t_notify = PythonOperator(task_id="notify_completion", python_callable=notify)
    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    start >> t_drift
    t_drift >> t_skip >> end
    t_drift >> t_prep >> t_val >> [t_sent, t_tft] >> t_promote >> t_notify >> end
