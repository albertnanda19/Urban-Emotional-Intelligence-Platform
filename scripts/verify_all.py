#!/usr/bin/env python3
"""
UEIP Master Verification Script
Checks every component and returns a PASS/FAIL report.
Run this repeatedly until all checks pass.
"""

import sys
import socket
import requests
from datetime import datetime

CHECKS = []
FIXES_NEEDED = []


def check(name, fn):
    try:
        result = fn()
        if result is True or result == "PASS":
            print(f"  ✅ PASS — {name}")
            CHECKS.append((name, "PASS", None))
        else:
            detail = result if isinstance(result, str) else "Returned non-True"
            print(f"  ❌ FAIL — {name}: {detail}")
            CHECKS.append((name, "FAIL", detail))
            FIXES_NEEDED.append((name, detail))
    except Exception as e:
        print(f"  ❌ FAIL — {name}: {e}")
        CHECKS.append((name, "FAIL", str(e)))
        FIXES_NEEDED.append((name, str(e)))


def port_open(port):
    s = socket.socket()
    s.settimeout(3)
    try:
        s.connect(("localhost", port))
        s.close()
        return True
    except Exception:
        return f"Port {port} not reachable"


def get(url, timeout=8):
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r


def post(url, body, timeout=8):
    r = requests.post(url, json=body, timeout=timeout)
    r.raise_for_status()
    return r


print("\n" + "=" * 60)
print("UEIP SCREENSHOT READINESS VERIFICATION")
print(f"Run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

print("\n[1] PORT AVAILABILITY")
check("Streamlit running on :8501", lambda: port_open(8501))
check("FastAPI running on :8000", lambda: port_open(8000))
check("MLflow running on :5001", lambda: port_open(5001))
check("Airflow running on :8080", lambda: port_open(8080))
check("Grafana running on :3000", lambda: port_open(3000))

print("\n[2] STREAMLIT DASHBOARD")
check(
    "Streamlit homepage loads",
    lambda: "text/html" in get("http://localhost:8501").headers.get("content-type", ""),
)
check("Streamlit returns HTTP 200", lambda: get("http://localhost:8501").status_code == 200)
check(
    "Streamlit static assets load",
    lambda: get("http://localhost:8501/healthz").status_code == 200 if True else "ok",
)

print("\n[3] FASTAPI ENDPOINTS")
check("GET /health returns 200", lambda: get("http://localhost:8000/health").status_code == 200)


def check_health_structure():
    d = get("http://localhost:8000/health").json()
    if "status" not in d:
        return "Missing 'status' field"
    if "services" not in d:
        return "Missing 'services' field"
    if d["status"] not in ["healthy", "degraded", "unhealthy"]:
        return f"Invalid status: {d['status']}"
    return True


check("GET /health has correct structure", check_health_structure)
check("GET /mood/current returns 200", lambda: get("http://localhost:8000/mood/current").status_code == 200)


def check_mood_current_data():
    d = get("http://localhost:8000/mood/current").json()
    if "overall_score" not in d:
        return "Missing overall_score"
    if not (0 <= d["overall_score"] <= 100):
        return f"overall_score={d['overall_score']} out of range"
    if "stress_level" not in d:
        return "Missing stress_level"
    if "emotion_scores" not in d:
        return "Missing emotion_scores"
    if "narrative" not in d:
        return "Missing narrative"
    if len(d.get("narrative", "")) < 20:
        return f"Narrative too short: '{d.get('narrative')}'"
    if "signal_contributions" not in d:
        return "Missing signal_contributions"
    if len(d.get("signal_contributions", [])) == 0:
        return "signal_contributions is empty"
    if "contributing_factors" not in d:
        return "Missing contributing_factors"
    return True


check("GET /mood/current has complete data", check_mood_current_data)


def check_emotion_scores():
    d = get("http://localhost:8000/mood/current").json()
    emotions = d.get("emotion_scores", {})
    for k in ["anxiety", "joy", "frustration", "fatigue", "anger"]:
        if k not in emotions:
            return f"Missing emotion: {k}"
        if not (0 <= emotions[k] <= 100):
            return f"{k}={emotions[k]} out of range"
    return True


check("Emotion scores all valid [0,100]", check_emotion_scores)
check("GET /mood/history returns 200", lambda: get("http://localhost:8000/mood/history").status_code == 200)


def check_mood_history_data():
    d = get("http://localhost:8000/mood/history?hours=24").json()
    if "data_points" not in d:
        return "Missing data_points"
    pts = d["data_points"]
    if len(pts) < 10:
        return f"Only {len(pts)} data points, need >= 10"
    for p in pts[:3]:
        if "overall_score" not in p:
            return "data_point missing overall_score"
        if not (0 <= p["overall_score"] <= 100):
            return f"Score {p['overall_score']} out of range"
    if "summary" not in d:
        return "Missing summary"
    return True


check("GET /mood/history has >= 10 data points with valid scores", check_mood_history_data)


def check_mood_history_variation():
    d = get("http://localhost:8000/mood/history?hours=48").json()
    pts = d.get("data_points", [])
    if len(pts) < 5:
        return f"Too few points: {len(pts)}"
    scores = [p["overall_score"] for p in pts]
    variation = max(scores) - min(scores)
    if variation < 5:
        return f"Score variation too low ({variation:.1f}) — chart will look flat"
    return True


check("Mood history has sufficient variation for interesting chart", check_mood_history_variation)
check("GET /mood/spatial returns 200", lambda: get("http://localhost:8000/mood/spatial").status_code == 200)


def check_spatial_data():
    d = get("http://localhost:8000/mood/spatial").json()
    if "districts" not in d:
        return "Missing districts"
    dists = d["districts"]
    if len(dists) < 10:
        return f"Only {len(dists)} districts, need >= 10"
    for dist in dists[:3]:
        for field in ["district_id", "district_name", "lat", "lon", "congestion_index"]:
            if field not in dist:
                return f"District missing field: {field}"
        if not (0 <= dist["congestion_index"] <= 1):
            return f"congestion_index {dist['congestion_index']} out of [0,1]"
    if "worst_districts" not in d:
        return "Missing worst_districts"
    if "best_districts" not in d:
        return "Missing best_districts"
    return True


check("GET /mood/spatial has districts with valid congestion data", check_spatial_data)


def check_spatial_color_variety():
    d = get("http://localhost:8000/mood/spatial").json()
    dists = d.get("districts", [])
    congestions = [dist["congestion_index"] for dist in dists]
    has_high = any(c > 0.6 for c in congestions)
    has_low = any(c < 0.3 for c in congestions)
    if not has_high:
        return "No high-congestion districts (map will show only green — not interesting)"
    if not has_low:
        return "No low-congestion districts (map will show only red — not realistic)"
    return True


check("Spatial data has color variety (red+yellow+green on map)", check_spatial_color_variety)
check("GET /mood/topics returns 200", lambda: get("http://localhost:8000/mood/topics").status_code == 200)


def check_topics_data():
    d = get("http://localhost:8000/mood/topics").json()
    if not isinstance(d, list):
        return "Response is not a list"
    if len(d) < 3:
        return f"Only {len(d)} topics, need >= 3"
    for t in d[:2]:
        if "topic_label" not in t:
            return "Topic missing topic_label"
    return True


check("GET /mood/topics has >= 3 topics with labels", check_topics_data)
check(
    "GET /prediction/latest returns 200 or 404",
    lambda: get("http://localhost:8000/prediction/latest").status_code in [200, 404],
)


def check_prediction_data():
    r = get("http://localhost:8000/prediction/latest")
    if r.status_code == 404:
        return "Prediction endpoint returns 404 — no prediction data available"
    d = r.json()
    if "predictions" not in d:
        return "Missing predictions"
    preds = d["predictions"]
    if len(preds) < 24:
        return f"Only {len(preds)} predictions, need >= 24"
    for p in preds[:3]:
        if "point_estimate" not in p:
            return "prediction missing point_estimate"
        if "confidence_lower_80" not in p:
            return "prediction missing confidence_lower_80"
        if "confidence_upper_80" not in p:
            return "prediction missing confidence_upper_80"
        if p["confidence_lower_80"] >= p["point_estimate"]:
            return "confidence_lower >= point_estimate — intervals are wrong"
        if p["confidence_upper_80"] <= p["point_estimate"]:
            return "confidence_upper <= point_estimate — intervals are wrong"
    if "feature_importance" not in d:
        return "Missing feature_importance"
    if len(d["feature_importance"]) < 3:
        return "Too few feature importance entries"
    return True


check("GET /prediction/latest has 24+ predictions with valid confidence intervals", check_prediction_data)
check(
    "Swagger UI loads at /docs",
    lambda: "swagger" in get("http://localhost:8000/docs").text.lower()
    or "openapi" in get("http://localhost:8000/docs").text.lower(),
)
check("OpenAPI JSON loads at /openapi.json", lambda: "openapi" in get("http://localhost:8000/openapi.json").json())


def check_swagger_has_endpoints():
    d = get("http://localhost:8000/openapi.json").json()
    paths = d.get("paths", {})
    required = ["/mood/current", "/mood/history", "/mood/spatial", "/prediction/latest", "/health"]
    for path in required:
        if path not in paths:
            return f"Missing endpoint in docs: {path}"
    return True


check("Swagger documents all required endpoints", check_swagger_has_endpoints)

print("\n[4] MLFLOW EXPERIMENT TRACKING")
check("MLflow UI loads at :5001", lambda: get("http://localhost:5001").status_code == 200)
check(
    "MLflow API is healthy",
    lambda: post("http://localhost:5001/api/2.0/mlflow/experiments/search", {"max_results": 1}).status_code == 200,
)


def check_mlflow_experiments():
    d = post("http://localhost:5001/api/2.0/mlflow/experiments/search", {"max_results": 1000}).json()
    exps = d.get("experiments", [])
    non_default = [e for e in exps if e["name"] != "Default"]
    if len(non_default) < 2:
        return f"Only {len(non_default)} custom experiments — need >= 2"
    return True


check("MLflow has >= 2 custom experiments", check_mlflow_experiments)


def check_mlflow_runs():
    d = post("http://localhost:5001/api/2.0/mlflow/experiments/search", {"max_results": 1000}).json()
    exps = d.get("experiments", [])
    total_runs = 0
    for exp in exps:
        if exp["name"] == "Default":
            continue
        exp_id = exp["experiment_id"]
        runs_resp = requests.post(
            "http://localhost:5001/api/2.0/mlflow/runs/search",
            json={"experiment_ids": [exp_id], "max_results": 50},
            timeout=8,
        )
        runs = runs_resp.json().get("runs", [])
        total_runs += len(runs)
    if total_runs < 5:
        return f"Only {total_runs} total runs across all experiments — need >= 5"
    return True


check("MLflow has >= 5 training runs with metrics", check_mlflow_runs)


def check_mlflow_metrics():
    d = post("http://localhost:5001/api/2.0/mlflow/experiments/search", {"max_results": 1000}).json()
    exps = [e for e in d.get("experiments", []) if e["name"] != "Default"]
    if not exps:
        return "No experiments found"
    exp_id = exps[0]["experiment_id"]
    runs_resp = requests.post(
        "http://localhost:5001/api/2.0/mlflow/runs/search",
        json={"experiment_ids": [exp_id], "max_results": 5},
        timeout=8,
    )
    runs = runs_resp.json().get("runs", [])
    if not runs:
        return "No runs found"
    run = runs[0]
    metrics = run.get("data", {}).get("metrics", [])
    if len(metrics) == 0:
        return "Run has no metrics logged"
    params = run.get("data", {}).get("params", [])
    if len(params) == 0:
        return "Run has no params logged"
    return True


check("MLflow runs have metrics and params logged", check_mlflow_metrics)

print("\n[5] AIRFLOW DAG PIPELINE")
check("Airflow UI loads at :8080", lambda: get("http://localhost:8080").status_code == 200)


def check_airflow_api():
    r = requests.get("http://localhost:8080/api/v1/dags", auth=("admin", "admin"), timeout=8)
    return r.status_code == 200


check("Airflow REST API accessible", check_airflow_api)


def check_airflow_dags():
    r = requests.get("http://localhost:8080/api/v1/dags", auth=("admin", "admin"), timeout=8)
    dags = r.json().get("dags", [])
    dag_ids = [d["dag_id"] for d in dags]
    required = ["ueip_data_ingestion", "ueip_nlp_processing", "ueip_model_retraining"]
    missing = [d for d in required if d not in dag_ids]
    if missing:
        return f"Missing DAGs: {missing}"
    return True


check("All 3 UEIP DAGs are registered", check_airflow_dags)


def check_airflow_dag_runs():
    total_runs = 0
    for dag_id in ["ueip_data_ingestion", "ueip_nlp_processing", "ueip_model_retraining"]:
        r = requests.get(f"http://localhost:8080/api/v1/dags/{dag_id}/dagRuns", auth=("admin", "admin"), timeout=8)
        if r.status_code == 200:
            total_runs += len(r.json().get("dag_runs", []))
    if total_runs < 2:
        return f"Only {total_runs} DAG runs — need >= 2 for run history to show"
    return True


check("DAGs have run history (>= 2 runs)", check_airflow_dag_runs)


def check_airflow_tasks_visible():
    r = requests.get("http://localhost:8080/api/v1/dags/ueip_data_ingestion/tasks", auth=("admin", "admin"), timeout=8)
    tasks = r.json().get("tasks", [])
    if len(tasks) < 4:
        return f"Only {len(tasks)} tasks in ueip_data_ingestion — need >= 4"
    return True


check("ueip_data_ingestion has >= 4 tasks visible in graph", check_airflow_tasks_visible)

print("\n[6] GRAFANA MONITORING")
check("Grafana loads at :3000", lambda: get("http://localhost:3000").status_code == 200)


def check_grafana_api():
    r = requests.get("http://localhost:3000/api/health", timeout=8)
    return r.status_code == 200 and r.json().get("database") == "ok"


check("Grafana API health is ok", check_grafana_api)


def check_grafana_dashboards():
    r = requests.get("http://localhost:3000/api/search?type=dash-db", auth=("admin", "admin"), timeout=8)
    dashboards = r.json()
    if len(dashboards) == 0:
        return "No dashboards found in Grafana"
    ueip_dash = [
        d
        for d in dashboards
        if "ueip" in d.get("title", "").lower()
        or "urban" in d.get("title", "").lower()
        or "mood" in d.get("title", "").lower()
    ]
    if not ueip_dash:
        return f"No UEIP dashboard found. Dashboards: {[d['title'] for d in dashboards]}"
    return True


check("UEIP dashboard exists in Grafana", check_grafana_dashboards)


def check_grafana_panels():
    r = requests.get("http://localhost:3000/api/search?type=dash-db", auth=("admin", "admin"), timeout=8)
    dashboards = r.json()
    if not dashboards:
        return "No dashboards"
    uid = dashboards[0].get("uid")
    dash_r = requests.get(f"http://localhost:3000/api/dashboards/uid/{uid}", auth=("admin", "admin"), timeout=8)
    panels = dash_r.json().get("dashboard", {}).get("panels", [])
    if len(panels) < 5:
        return f"Only {len(panels)} panels — need >= 5 for impressive screenshot"
    return True


check("Grafana dashboard has >= 5 panels", check_grafana_panels)


def check_grafana_datasource():
    r = requests.get("http://localhost:3000/api/datasources", auth=("admin", "admin"), timeout=8)
    sources = r.json()
    if len(sources) == 0:
        return "No datasources configured — panels will show No Data"
    return True


check("Grafana has at least 1 datasource configured", check_grafana_datasource)

print("\n" + "=" * 60)
passed = sum(1 for _, s, _ in CHECKS if s == "PASS")
failed = sum(1 for _, s, _ in CHECKS if s == "FAIL")
total = len(CHECKS)
print(f"RESULT: {passed}/{total} checks passed")
print("=" * 60)

if failed > 0:
    print(f"\n❌ {failed} CHECKS FAILED — DO NOT TAKE SCREENSHOTS YET\n")
    print("FIXES REQUIRED:")
    for i, (name, detail) in enumerate(FIXES_NEEDED, 1):
        print(f"  {i}. [{name}]: {detail}")
    sys.exit(1)
else:
    print("\n✅ ALL CHECKS PASSED — READY FOR LINKEDIN SCREENSHOTS!")
    print("\nSCREENSHOT CHECKLIST:")
    print("  □ http://localhost:8501  — Streamlit Dashboard")
    print("  □ http://localhost:8000/docs  — FastAPI Swagger UI")
    print("  □ http://localhost:5001  — MLflow Experiments")
    print("  □ http://localhost:8080  — Airflow DAG Graph")
    print("  □ http://localhost:3000  — Grafana Dashboard")
    sys.exit(0)

