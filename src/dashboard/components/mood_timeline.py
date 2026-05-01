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
        if history_data and len(history_data) > 0:
            df_hist = pd.DataFrame(history_data)
            if "scored_at" in df_hist.columns and not df_hist.empty:
                df_hist["scored_at"] = pd.to_datetime(df_hist["scored_at"], errors="coerce")
                df_hist = df_hist.dropna(subset=["scored_at", "overall_score"])
                
                if not df_hist.empty:
                    fig.add_trace(go.Scatter(
                        x=df_hist["scored_at"].tolist(),
                        y=df_hist["overall_score"].tolist(),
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
        if prediction_data and len(prediction_data) > 0:
            df_pred = pd.DataFrame(prediction_data)
            required_cols = ["target_hour", "point_estimate", "confidence_lower_80", "confidence_upper_80"]
            
            if all(col in df_pred.columns for col in required_cols) and not df_pred.empty:
                df_pred["target_hour"] = pd.to_datetime(df_pred["target_hour"], errors="coerce")
                df_pred = df_pred.dropna(subset=["target_hour", "point_estimate",
                                                "confidence_lower_80", "confidence_upper_80"])
                
                if not df_pred.empty:
                    # Convert timestamps to strings to avoid pandas 2.0+ issues
                    target_hours = df_pred["target_hour"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
                    target_hours_rev = target_hours[::-1]
                    
                    # 80% confidence band
                    fig.add_trace(go.Scatter(
                        x=target_hours + target_hours_rev,
                        y=df_pred["confidence_upper_80"].tolist() + df_pred["confidence_lower_80"].tolist()[::-1],
                        fill="toself",
                        fillcolor="rgba(128, 0, 128, 0.2)",
                        line={"color": "rgba(255,255,255,0)"},
                        name="80% CI",
                        hoverinfo="skip",
                    ))

                    # Prediction line
                    fig.add_trace(go.Scatter(
                        x=target_hours,
                        y=df_pred["point_estimate"].tolist(),
                        mode="lines",
                        name="Prediction",
                        line={"color": "purple", "width": 2, "dash": "dash"},
                        hovertemplate=(
                            "Predicted: %{y:.1f}<br>"
                            "%{x|%H:%M %d %b}<br>"
                            "<extra></extra>"
                        ),
                    ))

                    # Skip vertical line to avoid plotly string timestamp issues
                    pass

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
