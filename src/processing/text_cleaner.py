"""Text preprocessing for Indonesian social media text.

This module provides comprehensive text cleaning for Indonesian tweets and news,
including HTML decoding, URL/mention removal, hashtag normalization,
Indonesian slang normalization, and feature extraction.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

import emoji
import nltk
import pandas as pd
from joblib import Parallel, delayed

# Download Indonesian stopwords if not present
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords

# Custom UEIP stopwords (Indonesian + social media specific)
CUSTOM_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu",
    "dengan", "untuk", "pada", "adalah", "akan", "juga",
    "sudah", "bisa", "ada", "rt", "amp",
}

# Indonesian social media abbreviation mappings
ABBREVIATION_MAP = {
    "gw": "saya",
    "gua": "saya",
    "gue": "saya",
    "lu": "kamu",
    "loe": "kamu",
    "udah": "sudah",
    "uda": "sudah",
    "dah": "sudah",
    "ga": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "enggak": "tidak",
    "gk": "tidak",
    "g": "tidak",
    "bgt": "banget",
    "bgtt": "banget",
    "bangett": "banget",
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "tp": "tapi",
    "tpi": "tapi",
    "krn": "karena",
    "karna": "karena",
    "emg": "memang",
    "emang": "memang",
    "bkn": "bukan",
    "utk": "untuk",
    "sdh": "sudah",
    "msh": "masih",
    "spy": "supaya",
    "pdhl": "padahal",
    "pda": "pada",
    "dr": "dari",
    "drpd": "daripada",
    "jgn": "jangan",
    "tdk": "tidak",
    "tsb": "tersebut",
    "dkk": "dan lainnya",
    "dll": "dan lain-lain",
    "dsb": "dan sebagainya",
    "dst": "dan seterusnya",
    "bs": "bisa",
    "blm": "belum",
    "lg": "lagi",
    "lbh": "lebih",
    "kpd": "kepada",
    "dlm": "dalam",
    "thn": "tahun",
    "th": "tahun",
    "bln": "bulan",
    "tgl": "tanggal",
    "utk": "untuk",
    "jd": "jadi",
    "jdi": "jadi",
    "jg": "juga",
    "sj": "saja",
    "aja": "saja",
    "doang": "saja",
    "mah": "saja",
    "koq": "kok",
    "ko": "kok",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "nnti": "nanti",
    "nti": "nanti",
    "skrg": "sekarang",
    "skarang": "sekarang",
    "bbrp": "beberapa",
    "org": "orang",
    "rj": "rujak",
}

# Negation words for feature extraction
NEGATION_WORDS = {"tidak", "bukan", "jangan", "belum", "tak", "enggak", "ga", "gak"}


@dataclass
class TextFeatures:
    """Features extracted from text before cleaning.

    Attributes:
        has_url: Whether text contains a URL.
        url_count: Number of URLs in text.
        mention_count: Number of @mentions.
        hashtag_count: Number of #hashtags.
        exclamation_count: Number of exclamation marks.
        question_count: Number of question marks.
        caps_ratio: Proportion of uppercase characters.
        emoji_count: Number of emojis.
        negation_present: Whether negation words are present.
        mentions: List of mentioned usernames.
        hashtags: List of hashtags (without #).
    """

    has_url: bool
    url_count: int
    mention_count: int
    hashtag_count: int
    exclamation_count: int
    question_count: int
    caps_ratio: float
    emoji_count: int
    negation_present: bool
    mentions: list[str]
    hashtags: list[str]


class IndonesianTextCleaner:
    """Text cleaner for Indonesian social media content.

    This class provides comprehensive text preprocessing including:
    - HTML entity decoding
    - URL and mention removal
    - Hashtag normalization
    - Indonesian slang normalization
    - Character repetition normalization
    - Feature extraction for downstream analysis
    """

    def __init__(self) -> None:
        """Initialize the text cleaner with stopwords and patterns."""
        # Load Indonesian stopwords and combine with custom
        try:
            indonesian_stopwords = set(stopwords.words("indonesian"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            indonesian_stopwords = set(stopwords.words("indonesian"))

        self.stopwords = indonesian_stopwords.union(CUSTOM_STOPWORDS)

        # Compile regex patterns
        self.url_pattern = re.compile(r"https?://\S+|www\.\S+")
        self.mention_pattern = re.compile(r"@(\w+)")
        self.hashtag_pattern = re.compile(r"#(\w+)")
        self.rt_pattern = re.compile(r"^\s*RT\s+", re.IGNORECASE)
        self.punctuation_pattern = re.compile(r"[^\w\s\.\!\?]")
        self.whitespace_pattern = re.compile(r"\s+")
        self.repeat_pattern = re.compile(r"(.)\1{2,}")

    def clean(self, text: str) -> str:
        """Clean a single text using the full pipeline.

        Args:
            text: Raw text to clean.

        Returns:
            Cleaned text.
        """
        if not text or not isinstance(text, str):
            return ""

        # 1. Decode HTML entities
        text = html.unescape(text)

        # 2. Remove URLs
        text = self.url_pattern.sub("", text)

        # 3. Remove @mentions (but preserve text after @ for analysis is done in extract_features)
        text = self.mention_pattern.sub(r"\1", text)  # Keep the username without @

        # 4. Remove hashtag symbol but keep text
        text = self.hashtag_pattern.sub(r"\1", text)

        # 5. Remove RT prefix
        text = self.rt_pattern.sub("", text)

        # 6. Normalize whitespace
        text = self.whitespace_pattern.sub(" ", text)

        # 7. Fix common Indonesian abbreviations
        words = text.split()
        normalized_words = []
        for word in words:
            lower_word = word.lower()
            if lower_word in ABBREVIATION_MAP:
                normalized_words.append(ABBREVIATION_MAP[lower_word])
            else:
                normalized_words.append(word)
        text = " ".join(normalized_words)

        # 8. Normalize repeated characters
        text = self.repeat_pattern.sub(r"\1\1", text)

        # 9. Lowercase
        text = text.lower()

        # 10. Remove extra punctuation (keep .!? as sentence boundaries)
        text = self.punctuation_pattern.sub(" ", text)

        # 11. Final whitespace normalization
        text = self.whitespace_pattern.sub(" ", text).strip()

        return text

    def clean_batch(self, texts: list[str], n_jobs: int = -1) -> list[str]:
        """Clean multiple texts in parallel.

        Args:
            texts: List of texts to clean.
            n_jobs: Number of parallel jobs (-1 for all cores).

        Returns:
            List of cleaned texts.
        """
        if n_jobs == 1:
            return [self.clean(text) for text in texts]

        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(self.clean)(text) for text in texts
        )
        return list(results)

    def extract_features(self, text: str) -> TextFeatures:
        """Extract metadata features from raw text.

        Args:
            text: Raw text to analyze.

        Returns:
            TextFeatures dataclass with extracted features.
        """
        if not text or not isinstance(text, str):
            return TextFeatures(
                has_url=False,
                url_count=0,
                mention_count=0,
                hashtag_count=0,
                exclamation_count=0,
                question_count=0,
                caps_ratio=0.0,
                emoji_count=0,
                negation_present=False,
                mentions=[],
                hashtags=[],
            )

        # URL features
        urls = self.url_pattern.findall(text)
        has_url = len(urls) > 0
        url_count = len(urls)

        # Mention features
        mentions = self.mention_pattern.findall(text)
        mention_count = len(mentions)

        # Hashtag features
        hashtags = self.hashtag_pattern.findall(text)
        hashtag_count = len(hashtags)

        # Punctuation counts
        exclamation_count = text.count("!")
        question_count = text.count("?")

        # Caps ratio (exclude spaces and punctuation)
        letters = [c for c in text if c.isalpha()]
        caps_count = sum(1 for c in letters if c.isupper())
        caps_ratio = caps_count / len(letters) if letters else 0.0

        # Emoji count
        emoji_count = emoji.emoji_count(text)

        # Negation detection
        text_lower = text.lower()
        negation_present = any(neg in text_lower for neg in NEGATION_WORDS)

        return TextFeatures(
            has_url=has_url,
            url_count=url_count,
            mention_count=mention_count,
            hashtag_count=hashtag_count,
            exclamation_count=exclamation_count,
            question_count=question_count,
            caps_ratio=caps_ratio,
            emoji_count=emoji_count,
            negation_present=negation_present,
            mentions=mentions,
            hashtags=hashtags,
        )

    def process_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "text",
    ) -> pd.DataFrame:
        """Apply cleaning and feature extraction to a DataFrame.

        Args:
            df: Input DataFrame.
            text_col: Name of the column containing text.

        Returns:
            DataFrame with cleaned_text and feature columns.
        """
        result_df = df.copy()

        # Extract features first (before cleaning)
        features_list = []
        for text in result_df[text_col]:
            features = self.extract_features(text)
            features_list.append({
                "feat_has_url": features.has_url,
                "feat_url_count": features.url_count,
                "feat_mention_count": features.mention_count,
                "feat_hashtag_count": features.hashtag_count,
                "feat_exclamation_count": features.exclamation_count,
                "feat_question_count": features.question_count,
                "feat_caps_ratio": features.caps_ratio,
                "feat_emoji_count": features.emoji_count,
                "feat_negation_present": features.negation_present,
                "feat_mentions": features.mentions,
                "feat_hashtags": features.hashtags,
            })

        # Add feature columns
        features_df = pd.DataFrame(features_list)
        result_df = pd.concat([result_df, features_df], axis=1)

        # Clean texts
        result_df["cleaned_text"] = self.clean_batch(result_df[text_col].tolist())

        return result_df


# Backward compatibility alias
TextCleaner = IndonesianTextCleaner
