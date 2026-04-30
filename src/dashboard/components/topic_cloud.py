"""Topic display component."""

from __future__ import annotations

from typing import Any

import streamlit as st


class TopicDisplay:
    """Topic cards display using Streamlit metrics."""

    # Sentiment emojis
    EMOJIS = {
        "positive": "😊",
        "negative": "😤",
        "neutral": "😐",
    }

    # Background colors based on sentiment
    COLORS = {
        "positive": "#d4edda",  # Light green
        "negative": "#f8d7da",  # Light red
        "neutral": "#e2e3e5",   # Light gray
    }

    @staticmethod
    def render(topics: list[dict[str, Any]]) -> None:
        """Render topic cards in a grid.

        Args:
            topics: List of topic dictionaries.
        """
        if not topics:
            st.info("No active topics to display")
            return

        # Create 3-column grid
        cols = st.columns(3)

        for idx, topic in enumerate(topics[:6]):  # Show top 6
            col = cols[idx % 3]

            sentiment = topic.get("sentiment_tendency", "neutral")
            emoji = TopicDisplay.EMOJIS.get(sentiment, "😐")
            bg_color = TopicDisplay.COLORS.get(sentiment, "#e2e3e5")

            with col:
                # Custom styled metric card
                st.markdown(f"""
                <div style="
                    background-color: {bg_color};
                    padding: 15px;
                    border-radius: 8px;
                    margin-bottom: 10px;
                    border-left: 4px solid {'#1D9E75' if sentiment == 'positive' else '#E24B4A' if sentiment == 'negative' else '#6c757d'};
                ">
                    <h4 style="margin: 0; font-size: 14px; color: #333;">{emoji} {topic.get('topic_label', 'Unknown')}</h4>
                    <p style="margin: 5px 0 0 0; font-size: 12px; color: #666;">
                        {topic.get('frequency_pct', 0):.1f}% of discussions
                    </p>
                    <p style="margin: 3px 0 0 0; font-size: 11px; color: #888;">
                        {', '.join(topic.get('keywords', [])[:3])}
                    </p>
                </div>
                """, unsafe_allow_html=True)
