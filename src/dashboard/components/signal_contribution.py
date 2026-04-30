"""Signal contribution chart component."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go


class SignalContributionChart:
    """Horizontal diverging bar chart for signal contributions."""

    @staticmethod
    def render(contributions: list[dict[str, Any]]) -> go.Figure:
        """Create signal contribution chart.

        Args:
            contributions: List of contribution dicts with source, direction, magnitude_pct.

        Returns:
            Plotly Figure object.
        """
        if not contributions:
            # Empty state
            fig = go.Figure()
            fig.update_layout(
                title="What's Driving the Mood?",
                annotations=[{
                    "text": "No contribution data available",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 14, "color": "gray"},
                }],
                height=200,
                template="plotly_white",
            )
            return fig

        df = pd.DataFrame(contributions)

        # Convert to signed values based on direction
        df["value"] = df.apply(
            lambda row: row.get("magnitude_pct", 0) if row.get("direction") == "positive" else -row.get("magnitude_pct", 0),
            axis=1,
        )

        # Sort by absolute value
        df["abs_value"] = df["value"].abs()
        df = df.sort_values("abs_value", ascending=True)

        # Colors based on value sign
        colors = ["#1D9E75" if v > 0 else "#E24B4A" for v in df["value"]]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            y=df["source"],
            x=df["value"],
            orientation="h",
            marker_color=colors,
            text=df["value"].apply(lambda x: f"{abs(x):.0f}%"),
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        ))

        fig.update_layout(
            title="What's Driving the Mood?",
            xaxis_title="Contribution (positive → negative)",
            yaxis_title="",
            xaxis={
                "range": [-100, 100],
                "zeroline": True,
                "zerolinecolor": "black",
                "zerolinewidth": 2,
            },
            height=250,
            template="plotly_white",
            margin={"l": 100, "r": 50, "t": 50, "b": 30},
            showlegend=False,
        )

        return fig
