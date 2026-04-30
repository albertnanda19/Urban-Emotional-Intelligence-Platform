"""BERTopic-based topic modeling for UEIP.

This module provides topic modeling using BERTopic with sentence transformers
for Indonesian and multilingual text, supporting temporal topic evolution.
"""

from __future__ import annotations

import os
import pickle
from datetime import datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from src.utils.config_loader import get_settings, load_config
from src.utils.logger import get_logger, setup_logging

setup_logging(get_settings().log_level)
LOGGER = get_logger(__name__)

# Jakarta-specific topic mapping from keywords
JAKARTA_TOPIC_MAPPINGS = {
    "krl": "Gangguan KRL Commuter",
    "commuterline": "Gangguan KRL Commuter",
    "delay": "Gangguan KRL Commuter",
    "mogok": "Gangguan KRL Commuter",
    "kereta": "Gangguan KRL Commuter",
    "macet": "Kemacetan Lalu Lintas",
    "kemacetan": "Kemacetan Lalu Lintas",
    "jalanan": "Kemacetan Lalu Lintas",
    "padat": "Kemacetan Lalu Lintas",
    "lalin": "Kemacetan Lalu Lintas",
    "banjir": "Banjir & Genangan",
    "genangan": "Banjir & Genangan",
    "hujan": "Banjir & Genangan",
    "tenggelam": "Banjir & Genangan",
    "panas": "Cuaca Panas Ekstrem",
    "terik": "Cuaca Panas Ekstrem",
    "gerah": "Cuaca Panas Ekstrem",
    "cuaca": "Cuaca Panas Ekstrem",
    "bmkg": "Cuaca Panas Ekstrem",
    "bbm": "Kenaikan Harga BBM",
    "bensin": "Kenaikan Harga BBM",
    "harga": "Kenaikan Harga BBM",
    "naik": "Kenaikan Harga BBM",
    "pertamax": "Kenaikan Harga BBM",
    "listrik": "Pemadaman Listrik",
    "mati": "Pemadaman Listrik",
    "pln": "Pemadaman Listrik",
    "padam": "Pemadaman Listrik",
    "transjakarta": "Transportasi Umum",
    "bus": "Transportasi Umum",
    "halte": "Transportasi Umum",
}

# Custom Indonesian stopwords for topic modeling
CUSTOM_STOPWORDS = [
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "akan", "juga", "sudah", "bisa", "ada", "rt", "amp", "ya", "sih",
    "deh", "dong", "loh", "kan", "kah", "nya", "pun", "lagu", "aja", "doang",
    "mah", "saja", "tuh", "gitu", "gini", "begitu", "begini", "kayak", "seperti",
]


class UEIPTopicModel:
    """BERTopic-based topic model for Indonesian social media.

    This model provides:
    - Multilingual sentence embeddings (supports Indonesian-English code-switching)
    - UMAP dimensionality reduction
    - HDBSCAN clustering
    - Class-based TF-IDF for topic representation
    - Temporal topic evolution tracking
    - Online learning support
    """

    def __init__(
        self,
        nr_topics: int = 20,
        model_path: str | None = None,
    ) -> None:
        """Initialize the topic model.

        Args:
            nr_topics: Number of topics to extract.
            model_path: Optional path to load existing model.
        """
        self.settings = get_settings()
        self.config = load_config()

        self.nr_topics = nr_topics
        self.model_path = model_path or "data/models/topic_model/bertopic_model"

        # Buffer for incremental updates
        self._update_buffer: list[str] = []
        self._buffer_threshold = 1000

        # Topic label mapping
        self.topic_labels: dict[int, str] = {}

        # Initialize or load model
        if model_path and os.path.exists(model_path):
            self.model = BERTopic.load(model_path)
            LOGGER.info(
                "topic model loaded from disk",
                source="topic_model",
                model_path=model_path,
            )
        else:
            self.model = None
            self._initialize_model()

    def _initialize_model(self) -> None:
        """Initialize a new BERTopic model with configured components."""
        # Sentence transformer for embeddings (multilingual for Indonesian-English)
        embedding_model = SentenceTransformer(
            "paraphrase-multilingual-MiniLM-L12-v2"
        )

        # UMAP for dimensionality reduction
        umap_model = UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=42,
        )

        # HDBSCAN for clustering
        hdbscan_model = HDBSCAN(
            min_cluster_size=10,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )

        # Count vectorizer with Indonesian stopwords
        vectorizer_model = CountVectorizer(
            stop_words=CUSTOM_STOPWORDS,
            min_df=2,
            ngram_range=(1, 2),
        )

        # Class-based TF-IDF
        ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)

        # KeyBERT for representation
        representation_model = KeyBERTInspired()

        # Initialize BERTopic
        self.model = BERTopic(
            embedding_model=embedding_model,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            ctfidf_model=ctfidf_model,
            representation_model=representation_model,
            nr_topics=self.nr_topics,
            calculate_probabilities=True,
            verbose=True,
        )

        LOGGER.info(
            "topic model initialized",
            source="topic_model",
            nr_topics=self.nr_topics,
        )

    def fit(
        self,
        texts: list[str],
        timestamps: list[datetime] | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Fit the topic model on texts.

        Args:
            texts: List of texts to fit on.
            timestamps: Optional list of timestamps for temporal topics.

        Returns:
            Tuple of (topic_ids, probabilities).
        """
        LOGGER.info(
            "fitting topic model",
            source="topic_model",
            num_texts=len(texts),
        )

        # Fit model
        topics, probs = self.model.fit_transform(texts)

        # Generate topic labels
        self._generate_topic_labels()

        # Log to MLflow
        self._log_model_info(texts)

        # Save model
        self._save_model()

        return topics, probs

    def _generate_topic_labels(self) -> None:
        """Generate human-readable labels for topics."""
        # Get topic info
        topic_info = self.model.get_topic_info()

        for _, row in topic_info.iterrows():
            topic_id = row["Topic"]

            if topic_id == -1:
                self.topic_labels[topic_id] = "Outlier/Noise"
                continue

            # Get top keywords
            keywords = self.model.get_topic(topic_id)
            if keywords:
                keyword_list = [word for word, _ in keywords[:10]]

                # Try to map to Jakarta-specific topics
                label = self._map_to_jakarta_topic(keyword_list)

                if not label:
                    # Use auto-generated label
                    label = " | ".join(keyword_list[:3])

                self.topic_labels[topic_id] = label
            else:
                self.topic_labels[topic_id] = f"Topic {topic_id}"

    def _map_to_jakarta_topic(self, keywords: list[str]) -> str | None:
        """Map keywords to Jakarta-specific topic labels.

        Args:
            keywords: List of topic keywords.

        Returns:
            Mapped label or None if no mapping found.
        """
        keyword_set = set(k.lower() for k in keywords)

        # Check for Jakarta-specific topic indicators
        for indicator, label in JAKARTA_TOPIC_MAPPINGS.items():
            if indicator in keyword_set:
                return label

        return None

    def _log_model_info(self, texts: list[str]) -> None:
        """Log model information to MLflow.
        """
        try:
            topic_info = self.model.get_topic_info()
            num_topics = len(topic_info) - 1  # Exclude -1 (outliers)
            outlier_count = topic_info[topic_info["Topic"] == -1]["Count"].values[0]
            outlier_pct = outlier_count / len(texts) * 100 if texts else 0

            with mlflow.start_run(run_name="topic-model-fit"):
                mlflow.log_params({
                    "nr_topics": self.nr_topics,
                    "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
                })
                mlflow.log_metrics({
                    "num_topics_found": num_topics,
                    "outlier_percentage": outlier_pct,
                    "documents_processed": len(texts),
                })

            LOGGER.info(
                "topic model logged to MLflow",
                source="topic_model",
                num_topics=num_topics,
                outlier_pct=outlier_pct,
            )
        except Exception as e:
            LOGGER.warning(
                "failed to log topic model to MLflow",
                source="topic_model",
                error=str(e),
            )

    def _save_model(self) -> None:
        """Save the topic model to disk."""
        os.makedirs(self.model_path, exist_ok=True)
        self.model.save(self.model_path, serialization="safetensors")

        # Save topic labels
        labels_path = os.path.join(self.model_path, "topic_labels.pkl")
        with open(labels_path, "wb") as f:
            pickle.dump(self.topic_labels, f)

        LOGGER.info(
            "topic model saved",
            source="topic_model",
            model_path=self.model_path,
        )

    def transform(self, texts: list[str]) -> tuple[list[int], list[float]]:
        """Transform new texts to get topic assignments.

        Args:
            texts: List of texts to transform.

        Returns:
            Tuple of (topic_ids, probabilities).
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        topics, probs = self.model.transform(texts)

        # Filter low confidence topics (< 0.3 probability -> outlier)
        topic_ids = []
        for i, topic in enumerate(topics):
            if isinstance(probs, np.ndarray) and probs.ndim > 1:
                max_prob = float(probs[i].max())
            else:
                max_prob = 1.0 if topic != -1 else 0.0

            if max_prob < 0.3:
                topic_ids.append(-1)
            else:
                topic_ids.append(topic)

        # Get max probability for each
        probabilities = [
            float(probs[i].max()) if isinstance(probs, np.ndarray) and probs.ndim > 1 else 1.0
            for i in range(len(texts))
        ]

        return topic_ids, probabilities

    def get_topic_over_time(
        self,
        texts: list[str],
        timestamps: list[datetime],
        nr_bins: int = 24,
    ) -> pd.DataFrame:
        """Get topic evolution over time.

        Args:
            texts: List of texts.
            timestamps: List of timestamps.
            nr_bins: Number of time bins.

        Returns:
            DataFrame with topic evolution.
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        topics_over_time = self.model.topics_over_time(
            texts,
            timestamps,
            nr_bins=nr_bins,
        )

        return topics_over_time

    def update_model_incrementally(self, new_texts: list[str]) -> None:
        """Update the model incrementally with new texts.

        Args:
            new_texts: List of new texts to add.
        """
        self._update_buffer.extend(new_texts)

        if len(self._update_buffer) >= self._buffer_threshold:
            LOGGER.info(
                "updating topic model incrementally",
                source="topic_model",
                buffer_size=len(self._update_buffer),
            )

            # Partial fit (online learning)
            self.model.partial_fit(self._update_buffer)

            # Clear buffer
            self._update_buffer = []

            # Re-generate labels
            self._generate_topic_labels()

            # Save updated model
            self._save_model()

            # Log update
            try:
                with mlflow.start_run(run_name="topic-model-update"):
                    mlflow.log_metric("incremental_update_size", len(self._update_buffer))
            except Exception:
                pass

    def get_dominant_topics(self, n: int = 5) -> list[dict[str, Any]]:
        """Get the top N dominant topics.

        Args:
            n: Number of topics to return.

        Returns:
            List of topic information dictionaries.
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        topic_info = self.model.get_topic_info()

        # Exclude outlier topic (-1)
        topic_info = topic_info[topic_info["Topic"] != -1]

        # Sort by count
        topic_info = topic_info.sort_values("Count", ascending=False)

        # Calculate total (for percentage)
        total = topic_info["Count"].sum()

        results = []
        for _, row in topic_info.head(n).iterrows():
            topic_id = row["Topic"]
            count = row["Count"]

            # Get keywords
            keywords_data = self.model.get_topic(topic_id)
            keywords = [word for word, _ in keywords_data[:10]] if keywords_data else []

            results.append({
                "topic_id": topic_id,
                "label": self.topic_labels.get(topic_id, f"Topic {topic_id}"),
                "keywords": keywords,
                "document_count": count,
                "frequency_pct": count / total * 100 if total > 0 else 0,
            })

        return results

    def explain_topic(self, topic_id: int) -> str:
        """Get human-readable explanation of a topic.

        Args:
            topic_id: Topic ID to explain.

        Returns:
            Human-readable topic explanation.
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")

        if topic_id == -1:
            return "Outlier/Noise: Texts that don't fit well into any topic cluster."

        # Get top 10 keywords
        keywords_data = self.model.get_topic(topic_id)
        keywords = [word for word, _ in keywords_data[:10]] if keywords_data else []

        label = self.topic_labels.get(topic_id, f"Topic {topic_id}")

        explanation = f"{label}\n\nTop keywords: {', '.join(keywords[:10])}"

        return explanation

    def get_topic_label(self, topic_id: int) -> str:
        """Get the label for a topic.

        Args:
            topic_id: Topic ID.

        Returns:
            Topic label string.
        """
        return self.topic_labels.get(topic_id, f"Topic {topic_id}")


# Backward compatibility alias
TopicModel = UEIPTopicModel
