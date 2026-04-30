"""IndoBERT sentiment classifier for Indonesian social media.

This module provides fine-tuned IndoBERT-based sentiment analysis
with 7 emotion labels for Indonesian text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
)

from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)


@dataclass
class SentimentResult:
    """Result of sentiment analysis on a single text.

    Attributes:
        source_id: ID of the source document.
        text: The analyzed text.
        label: Predicted emotion label.
        score: Confidence score (0-1).
        all_scores: Dictionary of all emotion scores.
        processing_time_ms: Processing time in milliseconds.
        model_version: Model version identifier.
    """

    source_id: str
    text: str
    label: str
    score: float
    all_scores: dict[str, float] = field(default_factory=dict)
    processing_time_ms: int = 0
    model_version: str = "indobert-base-1.0"


class IndoBERTSentimentClassifier:
    """IndoBERT-based sentiment classifier for Indonesian text.

    This classifier provides:
    - Fine-tuned IndoBERT-base-uncased model
    - 7 emotion labels: joy, sadness, anger, fear, frustration, anxiety, neutral
    - Batch inference support
    - Confidence thresholding
    - GPU acceleration if available
    """

    # Label mappings
    LABELS = ["joy", "sadness", "anger", "fear", "frustration", "anxiety", "neutral"]
    ID2LABEL = {i: label for i, label in enumerate(LABELS)}
    LABEL2ID = {label: i for i, label in enumerate(LABELS)}

    def __init__(
        self,
        model_name: str = "indolem/indobert-base-uncased",
        num_labels: int = 7,
        model_path: str | None = None,
    ) -> None:
        """Initialize the sentiment classifier.

        Args:
            model_name: HuggingFace model name or path.
            num_labels: Number of emotion labels.
            model_path: Optional path to fine-tuned model checkpoint.
        """
        self.settings = get_settings()
        self.config = load_config()

        # Get confidence threshold from config
        self.confidence_threshold = self.config.get("nlp", {}).get(
            "sentiment", {}
        ).get("confidence_threshold", 0.65)

        # Determine device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load tokenizer and model
        model_to_load = model_path if model_path else model_name

        self.tokenizer = AutoTokenizer.from_pretrained(model_to_load)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_to_load,
            num_labels=num_labels,
            id2label=self.ID2LABEL,
            label2id=self.LABEL2ID,
        )
        self.model.to(self.device)
        self.model.eval()

        LOGGER.info(
            "sentiment model loaded",
            source="sentiment_model",
            model_name=model_to_load,
            device=str(self.device),
            num_labels=num_labels,
        )

    def tokenize_batch(self, texts: list[str]) -> BatchEncoding:
        """Tokenize a batch of texts.

        Args:
            texts: List of texts to tokenize.

        Returns:
            BatchEncoding with tokenized inputs.
        """
        encoding = self.tokenizer(
            texts,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Move to device
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        return encoding

    def predict(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Predict sentiment for a batch of texts.

        Args:
            texts: List of texts to analyze.
            batch_size: Batch size for inference.

        Returns:
            List of prediction dictionaries.
        """
        results = []

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_results = self._predict_batch(batch_texts)
            results.extend(batch_results)

        return results

    def _predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict sentiment for a single batch.

        Args:
            texts: List of texts in the batch.

        Returns:
            List of prediction dictionaries for the batch.
        """
        # Tokenize
        inputs = self.tokenize_batch(texts)

        # Inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

        # Convert to predictions
        predictions = []
        for i, text in enumerate(texts):
            prob_vector = probs[i].cpu().numpy()

            # Get predicted label and confidence
            pred_idx = int(prob_vector.argmax())
            confidence = float(prob_vector[pred_idx])

            # Apply confidence threshold
            if confidence < self.confidence_threshold:
                label = "neutral"
                confidence = float(prob_vector[self.LABEL2ID["neutral"]])
            else:
                label = self.ID2LABEL[pred_idx]

            # Build all_scores dictionary
            all_scores = {
                self.ID2LABEL[j]: float(prob_vector[j])
                for j in range(len(self.LABELS))
            }

            predictions.append({
                "text": text,
                "label": label,
                "score": confidence,
                "all_scores": all_scores,
            })

        return predictions

    def predict_with_metadata(
        self,
        texts: list[str],
        source_ids: list[str],
    ) -> list[SentimentResult]:
        """Predict sentiment and attach metadata.

        Args:
            texts: List of texts to analyze.
            source_ids: List of source IDs matching texts.

        Returns:
            List of SentimentResult objects.
        """
        if len(texts) != len(source_ids):
            raise ValueError("texts and source_ids must have same length")

        start_time = time.time()

        # Get predictions
        predictions = self.predict(texts)

        # Build results with timing
        results = []
        total_time_ms = int((time.time() - start_time) * 1000)
        avg_time_ms = total_time_ms // len(texts) if texts else 0

        for i, pred in enumerate(predictions):
            result = SentimentResult(
                source_id=source_ids[i],
                text=texts[i],
                label=pred["label"],
                score=pred["score"],
                all_scores=pred["all_scores"],
                processing_time_ms=avg_time_ms,
                model_version="indobert-base-1.0",
            )
            results.append(result)

        return results

    def predict_single(self, text: str) -> dict[str, Any]:
        """Predict sentiment for a single text.

        Args:
            text: Text to analyze.

        Returns:
            Prediction dictionary.
        """
        results = self.predict([text])
        return results[0] if results else {"label": "neutral", "score": 0.0}


# Backward compatibility alias
SentimentModel = IndoBERTSentimentClassifier
