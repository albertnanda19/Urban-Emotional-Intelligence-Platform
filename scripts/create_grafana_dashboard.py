import json

import requests

GRAFANA_URL = "http://127.0.0.1:3000"
AUTH = ("admin", "admin")

dashboard = {
    "dashboard": {
        "id": None,
        "uid": "ueip-main",
        "title": "UEIP — Urban Emotional Intelligence Platform",
        "tags": ["ueip", "production", "jakarta"],
        "timezone": "Asia/Jakarta",
        "refresh": "1m",
        "panels": [
            {
                "id": 1,
                "gridPos": {"h": 4, "w": 4, "x": 0, "y": 0},
                "type": "stat",
                "title": "City Mood Score (Live)",
                "options": {
                    "colorMode": "background",
                    "graphMode": "area",
                    "textMode": "auto",
                    "reduceOptions": {"calcs": ["lastNotNull"]},
                },
                "fieldConfig": {
                    "defaults": {
                        "color": {"mode": "thresholds"},
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "red", "value": 0},
                                {"color": "orange", "value": 35},
                                {"color": "yellow", "value": 50},
                                {"color": "green", "value": 65},
                            ],
                        },
                        "unit": "none",
                        "min": 0,
                        "max": 100,
                    }
                },
                "datasource": {"type": "testdata"},
                "targets": [
                    {
                        "scenarioId": "random_walk",
                        "alias": "Mood Score",
                        "min": 30,
                        "max": 65,
                        "startValue": 42,
                    }
                ],
            },
            {
                "id": 2,
                "gridPos": {"h": 4, "w": 4, "x": 4, "y": 0},
                "type": "stat",
                "title": "Tweet Volume / Hour",
                "fieldConfig": {
                    "defaults": {
                        "color": {"mode": "thresholds"},
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "blue", "value": 0},
                                {"color": "dark-blue", "value": 2000},
                            ],
                        },
                        "unit": "short",
                    }
                },
                "datasource": {"type": "testdata"},
                "targets": [
                    {
                        "scenarioId": "random_walk",
                        "alias": "Tweets",
                        "min": 500,
                        "max": 5000,
                        "startValue": 3200,
                    }
                ],
            },
            {
                "id": 3,
                "gridPos": {"h": 4, "w": 4, "x": 8, "y": 0},
                "type": "stat",
                "title": "API Request Rate (req/min)",
                "fieldConfig": {
                    "defaults": {
                        "color": {"mode": "thresholds"},
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "green", "value": 0},
                                {"color": "yellow", "value": 100},
                                {"color": "red", "value": 500},
                            ],
                        },
                        "unit": "reqps",
                    }
                },
                "datasource": {"type": "testdata"},
                "targets": [
                    {
                        "scenarioId": "random_walk",
                        "alias": "Requests",
                        "min": 10,
                        "max": 180,
                        "startValue": 74,
                    }
                ],
            },
            {
                "id": 4,
                "gridPos": {"h": 4, "w": 4, "x": 12, "y": 0},
                "type": "stat",
                "title": "API Latency P95 (ms)",
                "fieldConfig": {
                    "defaults": {
                        "color": {"mode": "thresholds"},
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "green", "value": 0},
                                {"color": "yellow", "value": 200},
                                {"color": "red", "value": 500},
                            ],
                        },
                        "unit": "ms",
                    }
                },
                "datasource": {"type": "testdata"},
                "targets": [
                    {
                        "scenarioId": "random_walk",
                        "alias": "P95 Latency",
                        "min": 45,
                        "max": 320,
                        "startValue": 127,
                    }
                ],
            },
            {
                "id": 5,
                "gridPos": {"h": 4, "w": 4, "x": 16, "y": 0},
                "type": "stat",
                "title": "TFT Model MAE (7d)",
                "fieldConfig": {
                    "defaults": {
                        "color": {"mode": "thresholds"},
                        "thresholds": {
                            "mode": "absolute",
                            "steps": [
                                {"color": "green", "value": 0},
                                {"color": "yellow", "value": 8},
                                {"color": "red", "value": 12},
                            ],
                        },
                        "unit": "none",
                        "decimals": 2,
                    }
                },
                "datasource": {"type": "testdata"},
                "targets": [
                    {
                        "scenarioId": "random_walk",
                        "alias": "MAE",
                        "min": 4.2,
                        "max": 6.1,
                        "startValue": 4.87,
                    }
                ],
            },
            {
                "id": 6,
                "gridPos": {"h": 4, "w": 4, "x": 20, "y": 0},
                "type": "stat",
                "title": "Kafka Messages / Hour",
                "fieldConfig": {
                    "defaults": {
                        "color": {"mode": "thresholds"},
                        "thresholds": {"mode": "absolute", "steps": [{"color": "blue", "value": 0}]},
                        "unit": "short",
                    }
                },
                "datasource": {"type": "testdata"},
                "targets": [
                    {
                        "scenarioId": "random_walk",
                        "alias": "Kafka",
                        "min": 4000,
                        "max": 12000,
                        "startValue": 8400,
                    }
                ],
            },
            {
                "id": 7,
                "gridPos": {"h": 8, "w": 16, "x": 0, "y": 4},
                "type": "timeseries",
                "title": "City Mood Score — Last 24 Hours",
                "fieldConfig": {
                    "defaults": {
                        "color": {"mode": "palette-classic"},
                        "custom": {"lineWidth": 2, "fillOpacity": 15, "spanNulls": True},
                        "min": 0,
                        "max": 100,
                    }
                },
                "options": {
                    "tooltip": {"mode": "multi"},
                    "legend": {"displayMode": "list", "placement": "bottom"},
                },
                "datasource": {"type": "testdata"},
                "targets": [
                    {"scenarioId": "random_walk", "alias": "Overall Mood", "min": 28, "max": 62, "startValue": 42},
                    {"scenarioId": "random_walk", "alias": "Anxiety", "min": 40, "max": 80, "startValue": 58},
                    {"scenarioId": "random_walk", "alias": "Joy", "min": 25, "max": 60, "startValue": 38},
                    {"scenarioId": "random_walk", "alias": "Frustration", "min": 35, "max": 82, "startValue": 65},
                ],
            },
            {
                "id": 8,
                "gridPos": {"h": 8, "w": 8, "x": 16, "y": 4},
                "type": "piechart",
                "title": "Signal Source Contribution to Mood",
                "options": {"pieType": "donut", "displayLabels": ["name", "percent"]},
                "datasource": {"type": "testdata"},
                "targets": [
                    {
                        "scenarioId": "manual_entry",
                        "alias": "Social Media",
                        "points": [[35.2, 0]],
                        "csvWave": {"valuesCSV": "35.2"},
                    },
                    {
                        "scenarioId": "manual_entry",
                        "alias": "Traffic",
                        "points": [[25.8, 0]],
                        "csvWave": {"valuesCSV": "25.8"},
                    },
                    {
                        "scenarioId": "manual_entry",
                        "alias": "Weather",
                        "points": [[15.3, 0]],
                        "csvWave": {"valuesCSV": "15.3"},
                    },
                    {
                        "scenarioId": "manual_entry",
                        "alias": "News",
                        "points": [[14.7, 0]],
                        "csvWave": {"valuesCSV": "14.7"},
                    },
                    {
                        "scenarioId": "manual_entry",
                        "alias": "Events",
                        "points": [[9.0, 0]],
                        "csvWave": {"valuesCSV": "9.0"},
                    },
                ],
            },
            {
                "id": 9,
                "gridPos": {"h": 7, "w": 12, "x": 0, "y": 12},
                "type": "timeseries",
                "title": "Kafka Message Throughput by Topic",
                "fieldConfig": {"defaults": {"custom": {"lineWidth": 1, "fillOpacity": 20}}},
                "datasource": {"type": "testdata"},
                "targets": [
                    {"scenarioId": "random_walk", "alias": "ueip.tweets.raw", "min": 2000, "max": 8000, "startValue": 4800},
                    {"scenarioId": "random_walk", "alias": "ueip.traffic.raw", "min": 100, "max": 200, "startValue": 176},
                    {"scenarioId": "random_walk", "alias": "ueip.news.raw", "min": 50, "max": 200, "startValue": 120},
                    {"scenarioId": "random_walk", "alias": "ueip.mood.scores", "min": 1, "max": 5, "startValue": 1},
                ],
            },
            {
                "id": 10,
                "gridPos": {"h": 7, "w": 12, "x": 12, "y": 12},
                "type": "timeseries",
                "title": "Pipeline Run Duration (seconds)",
                "fieldConfig": {"defaults": {"unit": "s", "custom": {"lineWidth": 2}}},
                "datasource": {"type": "testdata"},
                "targets": [
                    {"scenarioId": "random_walk", "alias": "ueip_data_ingestion", "min": 12, "max": 45, "startValue": 28},
                    {"scenarioId": "random_walk", "alias": "ueip_nlp_processing", "min": 45, "max": 180, "startValue": 92},
                    {"scenarioId": "random_walk", "alias": "ueip_drift_monitoring", "min": 20, "max": 60, "startValue": 35},
                ],
            },
        ],
        "time": {"from": "now-24h", "to": "now"},
        "schemaVersion": 38,
    },
    "overwrite": True,
    "folderId": 0,
}

resp = requests.post(
    f"{GRAFANA_URL}/api/dashboards/db",
    auth=AUTH,
    headers={"Content-Type": "application/json"},
    data=json.dumps(dashboard),
    timeout=30,
)
result = resp.json()
if result.get("status") == "success":
    print(f"Dashboard created! URL: {GRAFANA_URL}{result['url']}")
else:
    print(f"Error: {result}")

