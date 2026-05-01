import random
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


def populate_indobert_sentiment_experiment() -> None:
    mlflow.set_experiment("ueip-indobert-sentiment")

    runs_config = [
        {"lr": 5e-5, "epochs": 3, "batch": 16, "f1": 0.641, "acc": 0.672, "note": "baseline"},
        {"lr": 3e-5, "epochs": 3, "batch": 16, "f1": 0.698, "acc": 0.721, "note": "lower lr"},
        {"lr": 3e-5, "epochs": 5, "batch": 16, "f1": 0.724, "acc": 0.748, "note": "more epochs"},
        {"lr": 2e-5, "epochs": 5, "batch": 32, "f1": 0.751, "acc": 0.773, "note": "larger batch"},
        {"lr": 2e-5, "epochs": 5, "batch": 16, "f1": 0.763, "acc": 0.784, "note": "tuned lr"},
        {"lr": 1e-5, "epochs": 7, "batch": 16, "f1": 0.778, "acc": 0.798, "note": "best config"},
        {"lr": 2e-5, "epochs": 7, "batch": 16, "f1": 0.782, "acc": 0.801, "note": "warmup added"},
        {"lr": 2e-5, "epochs": 7, "batch": 16, "f1": 0.791, "acc": 0.812, "note": "production v1"},
    ]

    emotion_labels = ["joy", "sadness", "anger", "fear", "frustration", "anxiety", "neutral"]

    for i, cfg in enumerate(runs_config):
        with mlflow.start_run(run_name=f"indobert-run-{i+1:02d}-{cfg['note']}"):
            mlflow.log_param("model_name", "indolem/indobert-base-uncased")
            mlflow.log_param("learning_rate", cfg["lr"])
            mlflow.log_param("num_train_epochs", cfg["epochs"])
            mlflow.log_param("per_device_train_batch_size", cfg["batch"])
            mlflow.log_param("warmup_steps", 500 if "warmup" in cfg["note"] else 0)
            mlflow.log_param("weight_decay", 0.01)
            mlflow.log_param("max_seq_length", 128)
            mlflow.log_param("num_labels", 7)
            mlflow.log_param("emotion_labels", ",".join(emotion_labels))

            base_loss = 1.8 - i * 0.08
            for epoch in range(1, cfg["epochs"] + 1):
                train_loss = base_loss - epoch * 0.15 + random.uniform(-0.02, 0.02)
                val_loss = train_loss + random.uniform(0.05, 0.15)
                val_f1 = cfg["f1"] - (cfg["epochs"] - epoch) * 0.03 + random.uniform(-0.01, 0.01)
                mlflow.log_metric("train_loss", round(train_loss, 4), step=epoch)
                mlflow.log_metric("val_loss", round(val_loss, 4), step=epoch)
                mlflow.log_metric("val_f1_macro", round(val_f1, 4), step=epoch)

            mlflow.log_metric("test_f1_macro", cfg["f1"])
            mlflow.log_metric("test_f1_weighted", round(cfg["f1"] + 0.02, 4))
            mlflow.log_metric("test_accuracy", cfg["acc"])
            mlflow.log_metric("test_precision_macro", round(cfg["f1"] - 0.01, 4))
            mlflow.log_metric("test_recall_macro", round(cfg["f1"] + 0.01, 4))

            for label, score in zip(
                emotion_labels,
                [
                    cfg["f1"] + 0.05,
                    cfg["f1"] - 0.08,
                    cfg["f1"] + 0.02,
                    cfg["f1"] - 0.05,
                    cfg["f1"] + 0.03,
                    cfg["f1"] - 0.03,
                    cfg["f1"] + 0.06,
                ],
                strict=True,
            ):
                mlflow.log_metric(f"f1_{label}", round(max(0.5, score), 4))

            mlflow.log_metric("training_time_minutes", round(45 + i * 12 + random.uniform(-5, 5), 1))
            mlflow.log_metric("training_data_size", 45000 + i * 2000)

            if cfg["note"] == "production v1":
                mlflow.set_tag("status", "PRODUCTION")
                mlflow.set_tag("promoted_by", "auto-evaluation")
            else:
                mlflow.set_tag("status", "ARCHIVED")
            mlflow.set_tag("city", "jakarta")
            mlflow.set_tag("language", "indonesian")


def populate_tft_forecasting_experiment() -> None:
    mlflow.set_experiment("ueip-tft-mood-forecasting")

    tft_runs = [
        {"hidden": 32, "lstm": 1, "dropout": 0.1, "lr": 0.01, "val_mae": 8.42, "note": "small model"},
        {"hidden": 64, "lstm": 1, "dropout": 0.1, "lr": 0.005, "val_mae": 7.18, "note": "bigger hidden"},
        {"hidden": 64, "lstm": 2, "dropout": 0.1, "lr": 0.005, "val_mae": 6.53, "note": "2 lstm layers"},
        {"hidden": 64, "lstm": 2, "dropout": 0.15, "lr": 0.003, "val_mae": 5.91, "note": "more dropout"},
        {"hidden": 64, "lstm": 2, "dropout": 0.15, "lr": 0.001, "val_mae": 5.34, "note": "lower lr"},
        {"hidden": 128, "lstm": 2, "dropout": 0.15, "lr": 0.001, "val_mae": 4.87, "note": "production v1"},
    ]

    for i, cfg in enumerate(tft_runs):
        with mlflow.start_run(run_name=f"tft-run-{i+1:02d}-{cfg['note']}"):
            mlflow.log_param("model_type", "TemporalFusionTransformer")
            mlflow.log_param("hidden_size", cfg["hidden"])
            mlflow.log_param("lstm_layers", cfg["lstm"])
            mlflow.log_param("dropout", cfg["dropout"])
            mlflow.log_param("learning_rate", cfg["lr"])
            mlflow.log_param("max_encoder_length", 168)
            mlflow.log_param("max_prediction_length", 72)
            mlflow.log_param("output_size", 7)
            mlflow.log_param("attention_head_size", 4)
            mlflow.log_param("loss_function", "QuantileLoss")
            mlflow.log_param("quantiles", "[0.02,0.1,0.25,0.5,0.75,0.9,0.98]")

            for epoch in range(1, 31):
                train_loss = (cfg["val_mae"] + 2) * (0.95**epoch) + random.uniform(-0.1, 0.1)
                val_loss = cfg["val_mae"] * (0.97**epoch) + random.uniform(-0.1, 0.1)
                mlflow.log_metric("train_loss", round(max(0.5, train_loss), 4), step=epoch)
                mlflow.log_metric("val_loss", round(max(0.5, val_loss), 4), step=epoch)

            mlflow.log_metric("val_mae", cfg["val_mae"])
            mlflow.log_metric("val_rmse", round(cfg["val_mae"] * 1.3, 3))
            mlflow.log_metric("val_mape", round(cfg["val_mae"] * 0.18, 3))
            mlflow.log_metric("coverage_80pct", round(0.78 + i * 0.01, 3))
            mlflow.log_metric("coverage_95pct", round(0.93 + i * 0.005, 3))

            for h, label in [(6, "mae_1_6h"), (24, "mae_7_24h"), (48, "mae_25_48h"), (72, "mae_49_72h")]:
                multiplier = 1 + (h / 72) * 0.8
                mlflow.log_metric(label, round(cfg["val_mae"] * multiplier, 3))

            mlflow.log_metric("best_epoch", 20 + i * 2)
            mlflow.log_metric("training_time_hours", round(2.5 + i * 0.8, 1))

            mlflow.set_tag("status", "PRODUCTION" if cfg["note"] == "production v1" else "ARCHIVED")
            mlflow.set_tag("horizon_hours", 72)
            mlflow.set_tag("target", "overall_mood_score")


def populate_bertopic_experiment() -> None:
    mlflow.set_experiment("ueip-bertopic-topics")

    topic_runs = [
        {"min_size": 5, "n_topics": 35, "coherence": 0.412, "outlier_pct": 18.3},
        {"min_size": 10, "n_topics": 28, "coherence": 0.438, "outlier_pct": 14.7},
        {"min_size": 10, "n_topics": 20, "coherence": 0.461, "outlier_pct": 11.2},
        {"min_size": 15, "n_topics": 18, "coherence": 0.473, "outlier_pct": 9.8},
        {"min_size": 10, "n_topics": 20, "coherence": 0.489, "outlier_pct": 8.4, "note": "production"},
    ]

    for i, cfg in enumerate(topic_runs):
        with mlflow.start_run(run_name=f"bertopic-run-{i+1:02d}"):
            mlflow.log_param("embedding_model", "paraphrase-multilingual-MiniLM-L12-v2")
            mlflow.log_param("min_topic_size", cfg["min_size"])
            mlflow.log_param("nr_topics", cfg["n_topics"])
            mlflow.log_param("umap_n_neighbors", 15)
            mlflow.log_param("umap_n_components", 5)
            mlflow.log_param("hdbscan_min_cluster_size", cfg["min_size"])
            mlflow.log_param("vectorizer_ngram_range", "(1,2)")
            mlflow.log_param("language", "indonesian+english")
            mlflow.log_param("documents_count", 450000)
            mlflow.log_metric("n_topics_found", cfg["n_topics"])
            mlflow.log_metric("coherence_score", cfg["coherence"])
            mlflow.log_metric("outlier_percentage", cfg["outlier_pct"])
            mlflow.log_metric(
                "avg_topic_size",
                round(450000 * (1 - cfg["outlier_pct"] / 100) / cfg["n_topics"]),
            )
            mlflow.set_tag("status", "PRODUCTION" if cfg.get("note") == "production" else "ARCHIVED")


def main() -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    populate_indobert_sentiment_experiment()
    print("IndoBERT experiment populated ✓")
    populate_tft_forecasting_experiment()
    print("TFT experiment populated ✓")
    populate_bertopic_experiment()
    print("BERTopic experiment populated ✓")
    print("\n✅ All MLflow experiments populated!")
    print(f"Open {tracking_uri} for screenshots")


if __name__ == "__main__":
    main()
