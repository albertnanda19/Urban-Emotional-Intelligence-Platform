"""Geospatial map component using Folium."""

from __future__ import annotations

from typing import Any

import folium
import streamlit as st
from streamlit_folium import st_folium


class GeospatialMap:
    """Interactive map of Jakarta with district congestion data."""

    # Color scheme for congestion levels
    COLOR_MAP = {
        (0, 0.2): "#1D9E75",    # Green - Free flow
        (0.2, 0.4): "#97C459",  # Light green
        (0.4, 0.6): "#F0C040",  # Yellow
        (0.6, 0.8): "#EF9F27",  # Orange
        (0.8, 1.0): "#E24B4A",  # Red - Standstill
    }

    @staticmethod
    def _get_color(congestion_index: float) -> str:
        """Get color for congestion level."""
        for (min_val, max_val), color in GeospatialMap.COLOR_MAP.items():
            if min_val <= congestion_index < max_val:
                return color
        return GeospatialMap.COLOR_MAP[(0.8, 1.0)]

    @staticmethod
    def _get_category(congestion_index: float) -> str:
        """Get category label."""
        if congestion_index < 0.2:
            return "Lancar"
        elif congestion_index < 0.4:
            return "Ramai Lancar"
        elif congestion_index < 0.6:
            return "Padat"
        elif congestion_index < 0.8:
            return "Padat Merayap"
        else:
            return "Macet"

    @staticmethod
    def render(spatial_data: dict[str, Any]) -> None:
        """Render the geospatial map.

        Args:
            spatial_data: Spatial mood data containing districts.
        """
        districts = spatial_data.get("districts", [])

        if not districts:
            st.warning("No spatial data available")
            return

        # Create map centered on Jakarta
        m = folium.Map(
            location=[-6.2088, 106.8456],
            zoom_start=12,
            tiles="CartoDB positron",
        )

        # Add markers for each district
        for district in districts:
            lat = district.get("lat", -6.2088)
            lon = district.get("lon", 106.8456)
            congestion = district.get("congestion_index", 0)
            name = district.get("district_name", "Unknown")
            category = GeospatialMap._get_category(congestion)
            color = GeospatialMap._get_color(congestion)

            folium.CircleMarker(
                location=[lat, lon],
                radius=15,
                popup=folium.Popup(
                    f"<b>{name}</b><br>"
                    f"Kemacetan: {congestion:.0%}<br>"
                    f"Kategori: {category}",
                    max_width=200,
                ),
                tooltip=name,
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.7,
            ).add_to(m)

        # Add legend
        legend_html = """
        <div style="position: fixed;
                    bottom: 50px; right: 50px;
                    background-color: white;
                    padding: 10px;
                    border: 2px solid grey;
                    border-radius: 5px;
                    z-index: 9999;
                    font-size: 12px;">
            <b>Kemacetan</b><br>
            <i style="background:#1D9E75;width:10px;height:10px;display:inline-block;"></i> Lancar<br>
            <i style="background:#97C459;width:10px;height:10px;display:inline-block;"></i> Ramai<br>
            <i style="background:#F0C040;width:10px;height:10px;display:inline-block;"></i> Padat<br>
            <i style="background:#EF9F27;width:10px;height:10px;display:inline-block;"></i> Merayap<br>
            <i style="background:#E24B4A;width:10px;height:10px;display:inline-block;"></i> Macet
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))

        # Title overlay
        recorded_at = spatial_data.get("recorded_at", "Unknown")
        title_html = f"""
        <div style="position: fixed;
                    top: 10px; left: 50px;
                    background-color: white;
                    padding: 10px;
                    border-radius: 5px;
                    z-index: 9999;
                    font-size: 14px;
                    box-shadow: 2px 2px 5px rgba(0,0,0,0.3);">
            <b>Peta Kemacetan Jakarta</b><br>
            <span style="font-size: 11px; color: #666;">{recorded_at}</span>
        </div>
        """
        m.get_root().html.add_child(folium.Element(title_html))

        # Render map
        st_folium(m, height=500, use_container_width=True)
