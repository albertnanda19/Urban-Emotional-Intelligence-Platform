"""Prediction chart component."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class PredictionChart:
    """Prediction chart with confidence intervals and feature importance."""

    @staticmethod
    def render(
        predictions: list[dict[str, Any]],
        historical: list[dict[str, Any]],
        feature_importance: dict[str, float] | None = None,
    ) -> go.Figure:
        """Create prediction chart with historical overlay.

        Args:
            predictions: List of prediction data points.
            historical: List of historical data points.
            feature_importance: Optional dict of feature importance scores.

        Returns:
            Plotly Figure object.
        """
        if feature_importance:
            # Create subplots: main chart + feature importance
            fig = make_subplots(
                rows=2, cols=1,
                row_heights=[0.7, 0.3],
                vertical_spacing=0.1,
                subplot_titles=("72-Hour Mood Forecast", "Top 5 Feature Importance"),
            )
        else:
            fig = go.Figure()

        # Historical data (last 24h)
        if historical:
            df_hist = pd.DataFrame(historical)
            if "scored_at" in df_hist.columns:
                df_hist["scored_at"] = pd.to_datetime(df_hist["scored_at"])

                fig.add_trace(go.Scatter(
                    x=df_hist["scored_at"],
                    y=df_hist["overall_score"],
                    mode="lines",
                    name="Historical (24h)",
                    line={"color": "#008080", "width": 2},
                    hovertemplate="%{y:.1f}<br>%{x|%H:%M}<extra>Historical</extra>",
                ), row=1, col=1)

        # Prediction data
        if predictions:
            df_pred = pd.DataFrame(predictions)
            if "target_hour" in df_pred.columns:
                df_pred["target_hour"] = pd.to_datetime(df_pred["target_hour"])

                # 95% CI (lighter)
                fig.add_trace(go.Scatter(
                    x=df_pred["target_hour"].tolist() + df_pred["target_hour"].tolist()[::-1],
                    y=df_pred["confidence_upper_95"].tolist() + df_pred["confidence_lower_95"].tolist()[::-1],
                    fill="toself",
                    fillcolor="rgba(128, 0, 128, 0.1)",
                    line={"color": "rgba(255,255,255,0)"},
                    name="95% CI",
                    hoverinfo="skip",
                    showlegend=True,
                ), row=1, col=1)

                # 80% CI
                fig.add_trace(go.Scatter(
                    x=df_pred["target_hour"].tolist() + df_pred["target_hour"].tolist()[::-1],
                    y=df_pred["confidence_upper_80"].tolist() + df_pred["confidence_lower_80"].tolist()[::-1],
                    fill="toself",
                    fillcolor="rgba(128, 0, 128, 0.2)",
                    line={"color": "rgba(255,255,255,0)"},
                    name="80% CI",
                    hoverinfo="skip",
                ), row=1, col=1)

                # Median prediction
                fig.add_trace(go.Scatter(
                    x=df_pred["target_hour"],
                    y=df_pred["point_estimate"],
                    mode="lines+markers",
                    name="Prediction (median)",
                    line={"color": "purple", "width": 2, "dash": "dash"},
                    marker={"size": 4},
                    hovertemplate="%{y:.1f}<br>%{x|%H:%M %d %b}<extra>Prediction</extra>",
                ), row=1, col=1)

        # Stress level zones (background)
        fig.add_hrect(y0=0, y1=35, line_width=0, fillcolor="red", opacity=0.1, row=1, col=1)
        fig.add_hrect(y0=35, y1=45, line_width=0, fillcolor="orange", opacity=0.1, row=1, col=1)
        fig.add_hrect(y0=45, y1=55, line_width=0, fillcolor="yellow", opacity=0.1, row=1, col=1)
        fig.add_hrect(y0=55, y1=65, line_width=0, fillcolor="lightgreen", opacity=0.1, row=1, col=1)
        fig.add_hrect(y0=65, y1=100, line_width=0, fillcolor="green", opacity=0.1, row=1, col=1)

        # Vertical NOW line
        if historical and predictions:
            now = pd.to_datetime(predictions[0]["target_hour"]) if predictions else None
            if now:
                fig.add_vline(x=now, line_dash="dash", line_color="black", annotation_text="NOW", row=1, col=1)

        # Feature importance bar chart
        if feature_importance:
            # Sort and take top 5
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
            features = [f[0] for f in sorted_features]
            scores = [f[1] for f in sorted_features]

            fig.add_trace(go.Bar(
                x=scores,
                y=features,
                orientation="h",
                marker_color="teal",
                text=[f"{s:.2f}" for s in scores],
                textposition="outside",
                hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            ), row=2, col=1)

        # Update layout
        fig.update_layout(
            height=500,
            template="plotly_white",
            showlegend=True,
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            margin={"l": 50, "r": 50, "t": 80, "b": 50},
        )

        # Update y-axes
        fig.update_yaxes(range=[0, 100], title_text="Mood Score", row=1, col=1)
        fig.update_xaxes(title_text="Time", row=1, col=1)

        if feature_importance:
            fig.update_yaxes(title_text="Feature", row=2, col=1)
            fig.update_xaxes(title_text="Importance (SHAP)", row=2, col=1)

        return fig
