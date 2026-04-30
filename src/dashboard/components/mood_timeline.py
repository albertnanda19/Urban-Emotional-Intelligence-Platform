"""Mood timeline chart component."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go


class MoodTimeline:
    """Mood timeline chart with historical and prediction data."""

    @staticmethod
    def render(
        history_data: list[dict[str, Any]],
        prediction_data: list[dict[str, Any]] | None = None,
    ) -> go.Figure:
        """Create mood timeline chart.

        Args:
            history_data: Historical mood data points.
            prediction_data: Optional prediction data points.

        Returns:
            Plotly Figure object.
        """
        fig = go.Figure()

        # Historical data
        if history_data:
            df_hist = pd.DataFrame(history_data)
            if "scored_at" in df_hist.columns:
                df_hist["scored_at"] = pd.to_datetime(df_hist["scored_at"])

                fig.add_trace(go.Scatter(
                    x=df_hist["scored_at"],
                    y=df_hist["overall_score"],
                    mode="lines+markers",
                    name="Historical",
                    line={"color": "#008080", "width": 2},
                    marker={"size": 6, "color": "#008080"},
                    hovertemplate=(
                        "Score: %{y:.1f}<br>"
                        "%{x|%H:%M %d %b}<br>"
                        "<extra></extra>"
                    ),
                ))

        # Prediction data with confidence bands
        if prediction_data:
            df_pred = pd.DataFrame(prediction_data)
            if "target_hour" in df_pred.columns:
                df_pred["target_hour"] = pd.to_datetime(df_pred["target_hour"])

                # 80% confidence band
                fig.add_trace(go.Scatter(
                    x=df_pred["target_hour"].tolist() + df_pred["target_hour"].tolist()[::-1],
                    y=df_pred["confidence_upper_80"].tolist() + df_pred["confidence_lower_80"].tolist()[::-1],
                    fill="toself",
                    fillcolor="rgba(128, 0, 128, 0.2)",
                    line={"color": "rgba(255,255,255,0)"},
                    name="80% CI",
                    hoverinfo="skip",
                ))

                # Prediction line
                fig.add_trace(go.Scatter(
                    x=df_pred["target_hour"],
                    y=df_pred["point_estimate"],
                    mode="lines",
                    name="Prediction",
                    line={"color": "purple", "width": 2, "dash": "dash"},
                    hovertemplate=(
                        "Predicted: %{y:.1f}<br>"
                        "%{x|%H:%M %d %b}<br>"
                        "<extra></extra>"
                    ),
                ))

                # Vertical "Now" line
                now = df_pred["target_hour"].min()
                fig.add_vline(
                    x=now,
                    line_dash="dash",
                    line_color="gray",
                    annotation_text="Now",
                    annotation_position="top",
                )

        # Reference lines
        fig.add_hline(y=35, line_dash="dash", line_color="red", annotation_text="Critical")
        fig.add_hline(y=50, line_dash="dash", line_color="gray", annotation_text="Neutral")
        fig.add_hline(y=65, line_dash="dash", line_color="green", annotation_text="Positive")

        fig.update_layout(
            title="City Mood Score — Last 24h & Next 24h Forecast",
            xaxis_title="Time (WIB)",
            yaxis_title="Mood Score",
            yaxis_range=[0, 100],
            height=400,
            template="plotly_white",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            margin={"l": 50, "r": 50, "t": 80, "b": 50},
        )

        return fig
