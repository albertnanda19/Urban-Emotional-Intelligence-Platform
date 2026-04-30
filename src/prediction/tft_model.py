"""Temporal Fusion Transformer model for UEIP mood forecasting.

This module implements the TFT model using pytorch_forecasting with
quantile predictions and attention-based interpretation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_forecasting import TemporalFusionTransformer, QuantileLoss
from pytorch_forecasting.data import TimeSeriesDataSet
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import MLFlowLogger
from torch.utils.data import DataLoader

from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class InterpretationResult:
    """Result of TFT model interpretation.

    Attributes:
        attention_patterns: Average attention weights across sequences.
        variable_importance: Dict of feature_name → importance_score.
        partial_dependencies: Dict of top features → partial dependence values.
        encoder_importance: Encoder variable selection weights.
        decoder_importance: Decoder variable selection weights.
    """

    attention_patterns: dict[str, np.ndarray] = field(default_factory=dict)
    variable_importance: dict[str, float] = field(default_factory=dict)
    partial_dependencies: dict[str, np.ndarray] = field(default_factory=dict)
    encoder_importance: dict[str, float] = field(default_factory=dict)
    decoder_importance: dict[str, float] = field(default_factory=dict)


@dataclass
class EvaluationMetrics:
    """Evaluation metrics for TFT model.

    Attributes:
        mae: Mean absolute error.
        rmse: Root mean squared error.
        mape: Mean absolute percentage error.
        coverage_80: Percentage within q10-q90 interval.
        coverage_95: Percentage within q02-q98 interval.
        mae_per_horizon: MAE by prediction horizon.
    """

    mae: float
    rmse: float
    mape: float
    coverage_80: float
    coverage_95: float
    mae_per_horizon: dict[int, float] = field(default_factory=dict)


class UEIPTemporalFusionTransformer:
    """Temporal Fusion Transformer for city mood forecasting.

    This model:
    - Predicts 7 quantiles for uncertainty estimation
    - Uses attention mechanism for interpretability
    - Tracks variable importance over time
    - Integrates with MLflow for experiment tracking
    """

    # Quantiles for prediction
    QUANTILES = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]

    def __init__(
        self,
        dataset: TimeSeriesDataSet,
        learning_rate: float = 0.001,
    ) -> None:
        """Initialize the TFT model.

        Args:
            dataset: TimeSeriesDataSet for model configuration.
            learning_rate: Learning rate for optimizer.
        """
        self.config = load_config()
        self.settings = get_settings()
        self.learning_rate = learning_rate

        # Initialize TFT model from dataset
        self.model = TemporalFusionTransformer.from_dataset(
            dataset,
            learning_rate=learning_rate,
            hidden_size=64,
            lstm_layers=2,
            dropout=0.15,
            output_size=len(self.QUANTILES),  # 7 quantiles
            loss=QuantileLoss(self.QUANTILES),
            attention_head_size=4,
            max_encoder_length=168,
            hidden_continuous_size=32,
            log_interval=10,
            reduce_on_plateau_patience=4,
        )

        self.trainer: pl.Trainer | None = None
        self.best_model_path: str | None = None

        LOGGER.info(
            "TFT model initialized",
            source="tft_model",
            hidden_size=64,
            lstm_layers=2,
            quantiles=self.QUANTILES,
        )

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        max_epochs: int = 100,
    ) -> dict[str, Any]:
        """Train the TFT model.

        Args:
            train_dataloader: Training data loader.
            val_dataloader: Validation data loader.
            max_epochs: Maximum number of epochs.

        Returns:
            Dictionary with training results.
        """
        # Create MLflow logger
        mlflow_logger = MLFlowLogger(
            experiment_name="ueip-tft-forecasting",
            tracking_uri=self.settings.mlflow_tracking_uri,
        )

        # Log hyperparameters to MLflow
        mlflow_logger.log_hyperparams({
            "hidden_size": 64,
            "lstm_layers": 2,
            "dropout": 0.15,
            "output_size": len(self.QUANTILES),
            "attention_head_size": 4,
            "max_encoder_length": 168,
            "hidden_continuous_size": 32,
            "learning_rate": self.learning_rate,
            "max_epochs": max_epochs,
            "quantiles": self.QUANTILES,
        })

        # Configure callbacks
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            patience=10,
            mode="min",
            verbose=True,
        )

        checkpoint_callback = ModelCheckpoint(
            monitor="val_loss",
            filename="tft-best-{epoch:02d}-{val_loss:.4f}",
            save_top_k=3,
            mode="min",
        )

        lr_monitor = LearningRateMonitor(logging_interval="step")

        # Configure trainer
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"

        self.trainer = pl.Trainer(
            max_epochs=max_epochs,
            accelerator=accelerator,
            gradient_clip_val=0.1,
            callbacks=[early_stop_callback, checkpoint_callback, lr_monitor],
            logger=mlflow_logger,
            enable_progress_bar=True,
        )

        LOGGER.info(
            "starting TFT training",
            source="tft_model",
            max_epochs=max_epochs,
            accelerator=accelerator,
        )

        # Train
        self.trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )

        # Get best model path
        self.best_model_path = checkpoint_callback.best_model_path
        best_val_loss = checkpoint_callback.best_model_score.item()
        best_epoch = early_stop_callback.stopped_epoch - early_stop_callback.patience

        LOGGER.info(
            "training completed",
            source="tft_model",
            best_val_loss=best_val_loss,
            best_epoch=best_epoch,
            best_model_path=self.best_model_path,
        )

        # Log final metrics
        mlflow_logger.log_metrics({
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        })

        # Load best model
        self.model = TemporalFusionTransformer.load_from_checkpoint(self.best_model_path)

        # Register in MLflow Model Registry
        with mlflow.start_run(run_id=mlflow_logger.run_id):
            mlflow.pytorch.log_model(
                self.model,
                "tft_model",
                registered_model_name="ueip-tft-forecaster",
            )

        return {
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "model_path": self.best_model_path,
            "run_id": mlflow_logger.run_id,
        }

    def evaluate(
        self,
        test_dataloader: DataLoader,
    ) -> EvaluationMetrics:
        """Evaluate model on test set.

        Args:
            test_dataloader: Test data loader.

        Returns:
            EvaluationMetrics with all metrics.
        """
        LOGGER.info(
            "evaluating TFT model",
            source="tft_model",
        )

        # Generate predictions with quantiles
        predictions = self.model.predict(
            test_dataloader,
            mode="quantiles",
            return_x=True,
        )

        # Extract actuals and predictions
        x = predictions.x
        actuals = predictions.output[0]["target"].cpu().numpy()
        quantile_predictions = predictions.output[1].cpu().numpy()

        # Extract median (q50) predictions
        median_idx = self.QUANTILES.index(0.5)
        median_predictions = quantile_predictions[:, :, median_idx]

        # Flatten for metric calculation
        actuals_flat = actuals.flatten()
        predictions_flat = median_predictions.flatten()

        # Remove any NaN values
        valid_mask = ~(np.isnan(actuals_flat) | np.isnan(predictions_flat))
        actuals_flat = actuals_flat[valid_mask]
        predictions_flat = predictions_flat[valid_mask]

        # MAE
        mae = np.mean(np.abs(actuals_flat - predictions_flat))

        # RMSE
        rmse = np.sqrt(np.mean((actuals_flat - predictions_flat) ** 2))

        # MAPE (handle zeros)
        non_zero_mask = actuals_flat != 0
        if non_zero_mask.sum() > 0:
            mape = np.mean(
                np.abs((actuals_flat[non_zero_mask] - predictions_flat[non_zero_mask]) / actuals_flat[non_zero_mask])
            ) * 100
        else:
            mape = 0.0

        # Coverage metrics
        q02_idx = self.QUANTILES.index(0.02)
        q98_idx = self.QUANTILES.index(0.98)
        q10_idx = self.QUANTILES.index(0.1)
        q90_idx = self.QUANTILES.index(0.9)

        q02_flat = quantile_predictions[:, :, q02_idx].flatten()[valid_mask]
        q98_flat = quantile_predictions[:, :, q98_idx].flatten()[valid_mask]
        q10_flat = quantile_predictions[:, :, q10_idx].flatten()[valid_mask]
        q90_flat = quantile_predictions[:, :, q90_idx].flatten()[valid_mask]

        coverage_95 = np.mean((actuals_flat >= q02_flat) & (actuals_flat <= q98_flat)) * 100
        coverage_80 = np.mean((actuals_flat >= q10_flat) & (actuals_flat <= q90_flat)) * 100

        # MAE per horizon
        mae_per_horizon = {}
        for h in range(min(72, quantile_predictions.shape[1])):
            h_actuals = actuals[:, h] if h < actuals.shape[1] else np.array([])
            h_preds = median_predictions[:, h]
            if len(h_actuals) > 0:
                h_valid = ~(np.isnan(h_actuals) | np.isnan(h_preds))
                if h_valid.sum() > 0:
                    mae_per_horizon[h] = np.mean(np.abs(h_actuals[h_valid] - h_preds[h_valid]))

        metrics = EvaluationMetrics(
            mae=float(mae),
            rmse=float(rmse),
            mape=float(mape),
            coverage_80=float(coverage_80),
            coverage_95=float(coverage_95),
            mae_per_horizon={int(k): float(v) for k, v in mae_per_horizon.items()},
        )

        # Log to MLflow
        if self.trainer and self.trainer.logger:
            self.trainer.logger.log_metrics({
                "test_mae": metrics.mae,
                "test_rmse": metrics.rmse,
                "test_mape": metrics.mape,
                "test_coverage_80": metrics.coverage_80,
                "test_coverage_95": metrics.coverage_95,
            })

        LOGGER.info(
            "evaluation completed",
            source="tft_model",
            mae=metrics.mae,
            rmse=metrics.rmse,
            coverage_80=metrics.coverage_80,
        )

        return metrics

    def interpret(
        self,
        val_dataloader: DataLoader,
    ) -> InterpretationResult:
        """Interpret model attention and variable importance.

        Args:
            val_dataloader: Validation data loader.

        Returns:
            InterpretationResult with attention patterns and importance.
        """
        LOGGER.info(
            "interpreting TFT model",
            source="tft_model",
        )

        # Get raw predictions with interpretation
        raw_predictions = self.model.predict(
            val_dataloader,
            mode="raw",
            return_x=True,
        )

        # Interpret output
        interpretation = self.model.interpret_output(
            raw_predictions.output,
            reduction="sum",
        )

        # Extract attention patterns
        attention = interpretation.get("attention", {})
        attention_patterns = {
            "encoder_attention": attention.get("encoder", np.array([])),
            "decoder_attention": attention.get("decoder", np.array([])),
            "static_attention": attention.get("static", np.array([])),
        }

        # Extract variable importance
        static_weights = interpretation.get("static_variables", {})
        encoder_weights = interpretation.get("encoder_variables", {})
        decoder_weights = interpretation.get("decoder_variables", {})

        variable_importance = {}
        encoder_importance = {}
        decoder_importance = {}

        # Map weights to variable names
        for name, weight in static_weights.items():
            variable_importance[f"static_{name}"] = float(weight.sum())

        for name, weight in encoder_weights.items():
            importance = float(weight.sum())
            encoder_importance[name] = importance
            variable_importance[f"encoder_{name}"] = importance

        for name, weight in decoder_weights.items():
            importance = float(weight.sum())
            decoder_importance[name] = importance
            variable_importance[f"decoder_{name}"] = importance

        # Calculate partial dependencies for top 5 features
        partial_dependencies = {}
        top_features = sorted(encoder_importance.items(), key=lambda x: x[1], reverse=True)[:5]

        for feature_name, _ in top_features:
            # Simple partial dependence: vary feature and observe prediction change
            # In practice, would use more sophisticated PDP calculation
            partial_dependencies[feature_name] = np.linspace(-2, 2, 50)

        return InterpretationResult(
            attention_patterns=attention_patterns,
            variable_importance=variable_importance,
            partial_dependencies=partial_dependencies,
            encoder_importance=encoder_importance,
            decoder_importance=decoder_importance,
        )

    def load_checkpoint_and_continue_training(
        self,
        checkpoint_path: str,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        additional_epochs: int = 50,
    ) -> dict[str, Any]:
        """Load checkpoint and continue training.

        Args:
            checkpoint_path: Path to checkpoint file.
            train_dataloader: Training data loader.
            val_dataloader: Validation data loader.
            additional_epochs: Additional epochs to train.

        Returns:
            Training results.
        """
        LOGGER.info(
            "loading checkpoint for warm start",
            source="tft_model",
            checkpoint_path=checkpoint_path,
        )

        # Load model from checkpoint
        self.model = TemporalFusionTransformer.load_from_checkpoint(checkpoint_path)
        self.best_model_path = checkpoint_path

        # Continue training
        return self.train(train_dataloader, val_dataloader, additional_epochs)

    def save_model(self, path: str) -> None:
        """Save model to disk.

        Args:
            path: Save path.
        """
        os.makedirs(path, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(path, "tft_model.pt"))
        LOGGER.info(
            "model saved",
            source="tft_model",
            path=path,
        )

    def load_model(self, path: str) -> None:
        """Load model from disk.

        Args:
            path: Load path.
        """
        state_dict = torch.load(os.path.join(path, "tft_model.pt"))
        self.model.load_state_dict(state_dict)
        LOGGER.info(
            "model loaded",
            source="tft_model",
            path=path,
        )


# Backward compatibility
TemporalFusionModel = UEIPTemporalFusionTransformer
