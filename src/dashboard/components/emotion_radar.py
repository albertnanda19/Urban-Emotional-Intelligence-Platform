"""Emotion radar chart component."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go


class EmotionRadar:
    """Emotion radar/spider chart."""

    @staticmethod
    def render(
        emotion_scores: dict[str, float],
        compare_scores: dict[str, float] | None = None,
    ) -> go.Figure:
        """Create emotion radar chart.

        Args:
            emotion_scores: Current emotion scores (anxiety, joy, frustration, fatigue, anger).
            compare_scores: Optional comparison scores.

        Returns:
            Plotly Figure object.
        """
        categories = ["Anxiety", "Joy", "Frustration", "Fatigue", "Anger"]

        # Map keys to categories
        key_map = {
            "Anxiety": "anxiety",
            "Joy": "joy",
            "Frustration": "frustration",
            "Fatigue": "fatigue",
            "Anger": "anger",
        }

        values = [emotion_scores.get(key_map[cat], 50) for cat in categories]

        fig = go.Figure()

        # Primary trace
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],  # Close the shape
            theta=categories + [categories[0]],
            fill="toself",
            fillcolor="rgba(255, 127, 80, 0.3)",
            line={"color": "coral", "width": 2},
            name="Current",
            hovertemplate="%{theta}: %{r:.1f}<extra></extra>",
        ))

        # Comparison trace
        if compare_scores:
            compare_values = [compare_scores.get(key_map[cat], 50) for cat in categories]
            fig.add_trace(go.Scatterpolar(
                r=compare_values + [compare_values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                fillcolor="rgba(0, 128, 128, 0.2)",
                line={"color": "teal", "width": 2, "dash": "dash"},
                name="Last Week",
                hovertemplate="%{theta}: %{r:.1f}<extra></extra>",
            ))

        fig.update_layout(
            polar={
                "radialaxis": {
                    "visible": True,
                    "range": [0, 100],
                    "tickfont": {"size": 10},
                },
                "angularaxis": {
                    "tickfont": {"size": 12},
                },
            },
            showlegend=True,
            legend={"orientation": "h", "yanchor": "bottom", "y": -0.2},
            height=350,
            margin={"l": 50, "r": 50, "t": 30, "b": 50},
            template="plotly_white",
            title="Emotion Dimensions",
        )

        return fig
