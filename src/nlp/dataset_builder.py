"""Dataset builder for sentiment model training.

This module provides data loading and preparation for fine-tuning
IndoBERT on Indonesian social media sentiment analysis.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split


class SentimentDatasetBuilder:
    """Builder for creating sentiment analysis training datasets.

    This class loads and combines multiple Indonesian sentiment datasets:
    - IndoNLU SMSA dataset (positive/neutral/negative)
    - EmoT dataset (7 emotion labels)
    - Custom labeled data

    All datasets are remapped to a unified 7-label emotion schema.
    """

    # Unified label space
    LABELS = ["joy", "sadness", "anger", "fear", "frustration", "anxiety", "neutral"]
    LABEL2ID = {label: i for i, label in enumerate(LABELS)}
    ID2LABEL = {i: label for label, i in LABEL2ID.items()}

    def __init__(self) -> None:
        """Initialize the dataset builder."""
        self.smsa_data: pd.DataFrame | None = None
        self.emot_data: pd.DataFrame | None = None
        self.custom_data: pd.DataFrame | None = None

    def load_smsa_dataset(self) -> pd.DataFrame:
        """Load IndoNLU SMSA sentiment analysis dataset.

        Returns:
            DataFrame with text and remapped emotion labels.
        """
        # Load SMSA dataset from HuggingFace
        dataset = load_dataset("indonlp/indonlu", "smsa")

        # Convert to DataFrame
        train_df = pd.DataFrame(dataset["train"])
        validation_df = pd.DataFrame(dataset["validation"])
        test_df = pd.DataFrame(dataset["test"])

        # Combine all splits
        combined = pd.concat([train_df, validation_df, test_df], ignore_index=True)

        # Remap SMSA labels to emotion labels with confidence scores
        def remap_smsa(label: str) -> tuple[str, float]:
            """Map SMSA sentiment to emotion labels."""
            mapping = {
                "positive": ("joy", 0.7),
                "negative": ("frustration", 0.5),  # Could be anger or sadness too
                "neutral": ("neutral", 0.9),
            }
            return mapping.get(label.lower(), ("neutral", 0.5))

        remapped = combined["label"].apply(remap_smsa)
        combined["emotion_label"] = remapped.apply(lambda x: x[0])
        combined["confidence"] = remapped.apply(lambda x: x[1])

        # Rename text column
        combined = combined.rename(columns={"text": "text"})

        self.smsa_data = combined[["text", "emotion_label", "confidence"]].copy()
        return self.smsa_data

    def load_emot_dataset(self) -> pd.DataFrame:
        """Load EmoT emotion dataset.

        Returns:
            DataFrame with text and emotion labels.
        """
        try:
            # Try loading from HuggingFace
            dataset = load_dataset("alfaviae/EmoT-DataIndonesia", trust_remote_code=True)
        except Exception:
            # Fallback: create empty dataframe if not available
            return pd.DataFrame(columns=["text", "emotion_label", "confidence"])

        # Convert to DataFrame
        train_df = pd.DataFrame(dataset["train"])

        # EmoT label mapping to our schema
        emot_mapping = {
            "anger": "anger",
            "fear": "anxiety",  # Map fear to anxiety
            "happy": "joy",
            "love": "joy",  # Map love to joy
            "sadness": "sadness",
            "surprise": "neutral",  # Map surprise to neutral
            "others": "neutral",
        }

        # Map labels
        train_df["emotion_label"] = train_df["label"].map(emot_mapping)
        train_df["confidence"] = 1.0  # EmoT has ground truth labels

        # Rename column
        train_df = train_df.rename(columns={"text": "text"})

        self.emot_data = train_df[["text", "emotion_label", "confidence"]].copy()
        return self.emot_data

    def load_custom_dataset(self, csv_path: str) -> pd.DataFrame:
        """Load custom labeled CSV dataset.

        Args:
            csv_path: Path to CSV file with columns: text, emotion_label.

        Returns:
            DataFrame with text and emotion labels.
        """
        df = pd.read_csv(csv_path)

        # Ensure required columns exist
        if "text" not in df.columns or "emotion_label" not in df.columns:
            raise ValueError("CSV must have 'text' and 'emotion_label' columns")

        # Add confidence if not present
        if "confidence" not in df.columns:
            df["confidence"] = 1.0

        # Validate labels
        valid_labels = set(self.LABELS)
        invalid = df[~df["emotion_label"].isin(valid_labels)]
        if len(invalid) > 0:
            print(f"Warning: {len(invalid)} rows with invalid labels will be dropped")
            df = df[df["emotion_label"].isin(valid_labels)]

        self.custom_data = df[["text", "emotion_label", "confidence"]].copy()
        return self.custom_data

    def combine_and_remap(
        self,
        smsa_df: pd.DataFrame | None = None,
        emot_df: pd.DataFrame | None = None,
        custom_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Combine and remap all datasets to unified label space.

        Args:
            smsa_df: SMSA dataset DataFrame.
            emot_df: EmoT dataset DataFrame.
            custom_df: Custom dataset DataFrame.

        Returns:
            Combined DataFrame with unified emotion labels.
        """
        dfs = []

        if smsa_df is not None and not smsa_df.empty:
            dfs.append(smsa_df)
        elif self.smsa_data is not None:
            dfs.append(self.smsa_data)

        if emot_df is not None and not emot_df.empty:
            dfs.append(emot_df)
        elif self.emot_data is not None:
            dfs.append(self.emot_data)

        if custom_df is not None and not custom_df.empty:
            dfs.append(custom_df)
        elif self.custom_data is not None:
            dfs.append(self.custom_data)

        if not dfs:
            raise ValueError("No datasets provided for combining")

        # Combine all datasets
        combined = pd.concat(dfs, ignore_index=True)

        # Keep only valid labels
        valid_labels = set(self.LABELS)
        combined = combined[combined["emotion_label"].isin(valid_labels)]

        # Shuffle with fixed random state
        combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

        # Add label_id
        combined["label_id"] = combined["emotion_label"].map(self.LABEL2ID)

        return combined

    def split_dataset(
        self,
        df: pd.DataFrame,
        test_size: float = 0.15,
        val_size: float = 0.15,
        stratify_col: str = "emotion_label",
    ) -> tuple[Dataset, Dataset, Dataset]:
        """Split dataset into train/val/test sets.

        Args:
            df: Combined dataset DataFrame.
            test_size: Proportion for test set.
            val_size: Proportion for validation set.
            stratify_col: Column to stratify on.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset).
        """
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df[stratify_col],
            random_state=42,
        )

        # Second split: separate train and validation
        # Adjust val_size to account for reduced dataset size
        adjusted_val_size = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=adjusted_val_size,
            stratify=train_val_df[stratify_col],
            random_state=42,
        )

        # Convert to HuggingFace Datasets
        train_dataset = self.create_hf_dataset(train_df)
        val_dataset = self.create_hf_dataset(val_df)
        test_dataset = self.create_hf_dataset(test_df)

        return train_dataset, val_dataset, test_dataset

    def create_hf_dataset(self, df: pd.DataFrame) -> Dataset:
        """Convert pandas DataFrame to HuggingFace Dataset.

        Args:
            df: Input DataFrame.

        Returns:
            HuggingFace Dataset object.
        """
        # Select only needed columns
        data_dict = {
            "text": df["text"].tolist(),
            "label": df["label_id"].tolist(),
            "emotion_label": df["emotion_label"].tolist(),
        }

        # Add confidence if available
        if "confidence" in df.columns:
            data_dict["confidence"] = df["confidence"].tolist()

        # Create dataset with proper features
        features = {
            "text": "string",
            "label": "int64",
            "emotion_label": "string",
        }
        if "confidence" in data_dict:
            features["confidence"] = "float64"

        return Dataset.from_dict(data_dict, features=features)

    def get_label_distribution(self, df: pd.DataFrame) -> dict[str, int]:
        """Get distribution of emotion labels.

        Args:
            df: Dataset DataFrame.

        Returns:
            Dictionary mapping labels to counts.
        """
        return df["emotion_label"].value_counts().to_dict()

    def create_dataset_dict(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        test_dataset: Dataset,
    ) -> DatasetDict:
        """Create a DatasetDict from train/val/test datasets.

        Args:
            train_dataset: Training dataset.
            val_dataset: Validation dataset.
            test_dataset: Test dataset.

        Returns:
            HuggingFace DatasetDict.
        """
        return DatasetDict({
            "train": train_dataset,
            "validation": val_dataset,
            "test": test_dataset,
        })
