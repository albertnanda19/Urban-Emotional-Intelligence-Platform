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
            # Always use subplots even without feature importance to avoid row/col errors
            fig = make_subplots(
                rows=1, cols=1,
                subplot_titles=("72-Hour Mood Forecast",),
            )

        # Historical data (last 24h)
        if historical and len(historical) > 0:
            df_hist = pd.DataFrame(historical)
            if "scored_at" in df_hist.columns and not df_hist.empty:
                df_hist["scored_at"] = pd.to_datetime(df_hist["scored_at"], errors="coerce")
                df_hist = df_hist.dropna(subset=["scored_at", "overall_score"])
                
                if not df_hist.empty:
                    fig.add_trace(go.Scatter(
                        x=df_hist["scored_at"].tolist(),
                        y=df_hist["overall_score"].tolist(),
                        mode="lines",
                        name="Historical (24h)",
                        line={"color": "#008080", "width": 2},
                        hovertemplate="%{y:.1f}<br>%{x|%H:%M}<extra>Historical</extra>",
                    ), row=1, col=1)

        # Prediction data
        target_hours = None
        if predictions and len(predictions) > 0:
            df_pred = pd.DataFrame(predictions)
            required_cols = ["target_hour", "point_estimate", "confidence_lower_80", 
                           "confidence_upper_80", "confidence_lower_95", "confidence_upper_95"]
            
            if all(col in df_pred.columns for col in required_cols) and not df_pred.empty:
                df_pred["target_hour"] = pd.to_datetime(df_pred["target_hour"], errors="coerce")
                df_pred = df_pred.dropna(subset=["target_hour", "point_estimate",
                                                "confidence_lower_80", "confidence_upper_80",
                                                "confidence_lower_95", "confidence_upper_95"])
                
                if not df_pred.empty:
                    # Convert timestamps to strings for plotly to avoid pandas 2.0+ issues
                    target_hours = df_pred["target_hour"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
                    target_hours_rev = target_hours[::-1]
                    
                    # 95% CI (lighter)
                    fig.add_trace(go.Scatter(
                        x=target_hours + target_hours_rev,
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
                        x=target_hours + target_hours_rev,
                        y=df_pred["confidence_upper_80"].tolist() + df_pred["confidence_lower_80"].tolist()[::-1],
                        fill="toself",
                        fillcolor="rgba(128, 0, 128, 0.2)",
                        line={"color": "rgba(255,255,255,0)"},
                        name="80% CI",
                        hoverinfo="skip",
                    ), row=1, col=1)

                    # Median prediction
                    fig.add_trace(go.Scatter(
                        x=target_hours,
                        y=df_pred["point_estimate"].tolist(),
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

        # Vertical NOW line - skipped to avoid plotly string timestamp issues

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
