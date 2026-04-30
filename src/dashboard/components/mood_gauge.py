"""Mood gauge chart component."""

from __future__ import annotations

import plotly.graph_objects as go


class MoodGauge:
    """Interactive mood gauge using Plotly."""

    # Color zones for different mood ranges
    COLOR_ZONES = {
        "critical": (0, 25, "#E24B4A"),      # Red
        "high_stress": (25, 40, "#EF9F27"),   # Orange
        "elevated": (40, 55, "#F0C040"),      # Yellow
        "neutral": (55, 70, "#97C459"),       # Light green
        "positive": (70, 100, "#1D9E75"),     # Green
    }

    @staticmethod
    def render(overall_score: float, stress_level: str = "", label: str = "City Mood Score") -> go.Figure:
        """Create a mood gauge chart.

        Args:
            overall_score: Mood score 0-100.
            stress_level: Stress level label.
            label: Gauge label.

        Returns:
            Plotly Figure object.
        """
        fig = go.Figure()

        # Add gauge
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=overall_score,
            number={
                "font": {"size": 36, "color": "#2c3e50"},
                "suffix": "/100",
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#666",
                    "tickfont": {"size": 10},
                },
                "bar": {"color": "#2c3e50", "thickness": 0.75},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 2,
                "bordercolor": "#ccc",
                "steps": [
                    {"range": [0, 25], "color": "#E24B4A"},
                    {"range": [25, 40], "color": "#EF9F27"},
                    {"range": [40, 55], "color": "#F0C040"},
                    {"range": [55, 70], "color": "#97C459"},
                    {"range": [70, 100], "color": "#1D9E75"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 35,
                },
            },
            domain={"row": 0, "column": 0},
            title={
                "text": f"<b>{label}</b><br><span style='color:gray;font-size:12px'>{stress_level}</span>",
                "font": {"size": 14},
            },
        ))

        fig.update_layout(
            height=300,
            margin={"l": 0, "r": 0, "t": 40, "b": 0},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"family": "Arial, sans-serif"},
        )

        return fig
