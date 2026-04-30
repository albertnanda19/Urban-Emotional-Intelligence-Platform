"""Training workflow for UEIP sentiment models.

This module provides model training with MLflow tracking,
including checkpointing, evaluation, and model registry management.
"""

from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.transformers
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


class SentimentModelTrainer:
    """Trainer for fine-tuning IndoBERT sentiment models.

    This trainer provides:
    - MLflow experiment tracking
    - Checkpointing every epoch
    - Early stopping
    - Model registry management
    - Comprehensive evaluation metrics
    """

    def __init__(
        self,
        base_model: str = "indolem/indobert-base-uncased",
        output_dir: str = "data/models/sentiment",
        mlflow_experiment: str = "ueip-sentiment-training",
    ) -> None:
        """Initialize the model trainer.

        Args:
            base_model: Base model name from HuggingFace.
            output_dir: Directory to save model checkpoints.
            mlflow_experiment: MLflow experiment name.
        """
        self.settings = get_settings()
        self.config = load_config()

        self.base_model = base_model
        self.output_dir = output_dir
        self.mlflow_experiment = mlflow_experiment

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Set up MLflow
        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
        mlflow.set_experiment(mlflow_experiment)

        # Label mappings
        self.labels = ["joy", "sadness", "anger", "fear", "frustration", "anxiety", "neutral"]
        self.id2label = {i: label for i, label in enumerate(self.labels)}
        self.label2id = {label: i for i, label in enumerate(self.labels)}

        LOGGER.info(
            "model trainer initialized",
            source="model_trainer",
            base_model=base_model,
            output_dir=output_dir,
            mlflow_experiment=mlflow_experiment,
        )

    def _get_training_args(self) -> TrainingArguments:
        """Get training arguments for the trainer.

        Returns:
            TrainingArguments object.
        """
        return TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir="logs/trainer",
            logging_steps=100,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=4,
            report_to="none",  # We use MLflow manually
            save_total_limit=3,  # Keep only 3 checkpoints
            seed=42,
        )

    def compute_metrics(self, eval_pred: tuple) -> dict[str, float]:
        """Compute evaluation metrics.

        Args:
            eval_pred: Tuple of (predictions, labels).

        Returns:
            Dictionary of metrics.
        """
        predictions, labels = eval_pred
        preds = np.argmax(predictions, axis=1)

        # Calculate metrics
        accuracy = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro", zero_division=0)
        f1_weighted = f1_score(labels, preds, average="weighted", zero_division=0)
        precision_macro = precision_score(labels, preds, average="macro", zero_division=0)
        recall_macro = recall_score(labels, preds, average="macro", zero_division=0)

        # Per-class F1 scores
        per_class_f1 = f1_score(labels, preds, average=None, zero_division=0)

        metrics = {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
        }

        # Add per-class F1
        for i, label in self.id2label.items():
            metrics[f"f1_{label}"] = per_class_f1[i] if i < len(per_class_f1) else 0.0

        return metrics

    def train(
        self,
        train_dataset: Any,
        eval_dataset: Any,
    ) -> dict[str, Any]:
        """Train the sentiment model.

        Args:
            train_dataset: Training dataset.
            eval_dataset: Evaluation dataset.

        Returns:
            Dictionary with training metrics.
        """
        # Start MLflow run
        with mlflow.start_run(run_name="indobert-sentiment-finetune") as run:
            LOGGER.info(
                "training started",
                source="model_trainer",
                run_id=run.info.run_id,
            )

            # Log parameters
            training_args = self._get_training_args()
            mlflow.log_params({
                "base_model": self.base_model,
                "num_labels": len(self.labels),
                "epochs": training_args.num_train_epochs,
                "batch_size": training_args.per_device_train_batch_size,
                "warmup_steps": training_args.warmup_steps,
                "weight_decay": training_args.weight_decay,
                "train_size": len(train_dataset),
                "eval_size": len(eval_dataset),
            })

            # Load model and tokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.base_model,
                num_labels=len(self.labels),
                id2label=self.id2label,
                label2id=self.label2id,
            )

            # Tokenize datasets
            def tokenize_function(examples):
                return tokenizer(
                    examples["text"],
                    max_length=128,
                    padding="max_length",
                    truncation=True,
                )

            train_dataset = train_dataset.map(tokenize_function, batched=True)
            eval_dataset = eval_dataset.map(tokenize_function, batched=True)

            # Set format for PyTorch
            train_dataset.set_format(
                type="torch",
                columns=["input_ids", "attention_mask", "label"],
            )
            eval_dataset.set_format(
                type="torch",
                columns=["input_ids", "attention_mask", "label"],
            )

            # Initialize trainer
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                compute_metrics=self.compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            )

            # Train
            train_result = trainer.train()

            # Log metrics
            mlflow.log_metrics({
                "train_loss": train_result.training_loss,
                "train_runtime": train_result.metrics.get("train_runtime", 0),
            })

            # Evaluate on validation set
            eval_metrics = trainer.evaluate()

            # Log all eval metrics
            for key, value in eval_metrics.items():
                mlflow.log_metric(key, value)

            # Save best model
            best_model_dir = os.path.join(self.output_dir, "best_model")
            trainer.save_model(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)

            # Log model artifact
            mlflow.log_artifact(best_model_dir, "model")

            # Register model
            model_uri = f"runs:/{run.info.run_id}/model"
            model_version = mlflow.register_model(
                model_uri,
                "ueip-sentiment-indobert",
            )

            # Transition to Staging
            client = mlflow.tracking.MlflowClient()
            client.transition_model_version_stage(
                name="ueip-sentiment-indobert",
                version=model_version.version,
                stage="Staging",
            )

            LOGGER.info(
                "training completed",
                source="model_trainer",
                run_id=run.info.run_id,
                f1_macro=eval_metrics.get("eval_f1_macro", 0),
                model_version=model_version.version,
            )

            return {
                "run_id": run.info.run_id,
                "metrics": eval_metrics,
                "model_version": model_version.version,
                "model_dir": best_model_dir,
            }

    def evaluate_on_test(
        self,
        test_dataset: Any,
        model_dir: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate model on test dataset.

        Args:
            test_dataset: Test dataset.
            model_dir: Directory containing model checkpoint. If None, uses output_dir/best_model.

        Returns:
            Dictionary with test metrics.
        """
        if model_dir is None:
            model_dir = os.path.join(self.output_dir, "best_model")

        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)

        # Tokenize dataset
        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                max_length=128,
                padding="max_length",
                truncation=True,
            )

        test_dataset = test_dataset.map(tokenize_function, batched=True)
        test_dataset.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "label"],
        )

        # Initialize trainer for evaluation only
        training_args = TrainingArguments(
            output_dir="tmp_eval",
            per_device_eval_batch_size=32,
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            compute_metrics=self.compute_metrics,
        )

        # Evaluate
        test_metrics = trainer.evaluate(test_dataset)

        # Get predictions for confusion matrix
        predictions_output = trainer.predict(test_dataset)
        preds = np.argmax(predictions_output.predictions, axis=1)
        labels = predictions_output.label_ids

        # Generate classification report
        report = classification_report(
            labels,
            preds,
            target_names=self.labels,
            output_dict=True,
        )

        # Generate confusion matrix
        cm = confusion_matrix(labels, preds)

        # Log to MLflow
        with mlflow.start_run(run_id=mlflow.active_run().info.run_id if mlflow.active_run() else None):
            # Log test metrics
            for key, value in test_metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"test_{key}", value)

            # Create and save confusion matrix plot
            plt.figure(figsize=(10, 8))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=self.labels,
                yticklabels=self.labels,
            )
            plt.title("Confusion Matrix - Test Set")
            plt.ylabel("True Label")
            plt.xlabel("Predicted Label")
            plt.tight_layout()

            cm_path = os.path.join(self.output_dir, "confusion_matrix.png")
            plt.savefig(cm_path)
            mlflow.log_artifact(cm_path)
            plt.close()

        LOGGER.info(
            "test evaluation completed",
            source="model_trainer",
            test_f1_macro=test_metrics.get("eval_f1_macro", 0),
        )

        return {
            "metrics": test_metrics,
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
        }

    def promote_to_production(self, run_id: str) -> None:
        """Promote a model version to Production stage.

        Args:
            run_id: MLflow run ID of the model to promote.

        Raises:
            ValueError: If test F1_macro < 0.75.
        """
        client = mlflow.tracking.MlflowClient()

        # Get run metrics
        run = client.get_run(run_id)
        test_f1_macro = run.data.metrics.get("test_f1_macro", 0)

        # Check threshold
        if test_f1_macro < 0.75:
            raise ValueError(
                f"Cannot promote model to Production: "
                f"test_f1_macro ({test_f1_macro:.4f}) < 0.75 threshold. "
                f"Model metrics are too low."
            )

        # Find the model version associated with this run
        model_name = "ueip-sentiment-indobert"
        versions = client.search_model_versions(f"run_id='{run_id}'")

        if not versions:
            raise ValueError(f"No model version found for run_id: {run_id}")

        # Transition to Production
        for version in versions:
            if version.current_stage == "Staging":
                client.transition_model_version_stage(
                    name=model_name,
                    version=version.version,
                    stage="Production",
                )
                LOGGER.info(
                    "model promoted to production",
                    source="model_trainer",
                    model_name=model_name,
                    version=version.version,
                    test_f1_macro=test_f1_macro,
                )
                return

        raise ValueError("No model in Staging stage found for promotion")


# Backward compatibility alias
ModelTrainer = SentimentModelTrainer
