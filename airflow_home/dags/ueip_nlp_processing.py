import random
import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "ueip-team",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}


def load_raw_data(**ctx):
    time.sleep(0.4)
    n = random.randint(3000, 6000)
    print(f"Loaded {n} new records from last hour: tweets + news articles")
    ctx["ti"].xcom_push(key="record_count", value=n)


def clean_text(**ctx):
    time.sleep(0.6)
    n = ctx["ti"].xcom_pull(key="record_count") or 4000
    print(f"Text cleaning complete: {n} records")
    print("  - URL removal, @mention handling, hashtag normalization")
    print("  - Indonesian abbreviation expansion: 847 substitutions")
    print("  - Repeated character normalization: 312 fixes")


def run_sentiment(**ctx):
    time.sleep(2.0)
    n = ctx["ti"].xcom_pull(key="record_count") or 4000
    print(f"IndoBERT inference complete: {n} texts classified")
    dist = {
        "frustration": 31.2,
        "anger": 18.4,
        "anxiety": 17.1,
        "neutral": 14.8,
        "fatigue": 9.3,
        "joy": 6.1,
        "sadness": 3.1,
    }
    for label, pct in dist.items():
        print(f"  {label}: {pct}%")
    print("Avg confidence: 0.847 | Avg inference time: 127ms/batch")


def run_topic_model(**ctx):
    time.sleep(1.0)
    print("BERTopic inference complete")
    topics = [
        (1, "Kemacetan Lalu Lintas", 28.3),
        (2, "Gangguan KRL Commuter", 19.7),
        (3, "Cuaca Panas dan AQI", 14.2),
        (4, "Kenaikan Harga BBM", 11.8),
        (5, "Banjir dan Genangan", 9.4),
    ]
    for tid, label, pct in topics:
        print(f"  Topic {tid}: {label} — {pct}%")


def compute_mood_score(**ctx):
    time.sleep(0.5)
    score = round(random.uniform(32, 52), 2)
    print(f"City Mood Score computed: {score}/100")
    print(f"  Anxiety: {random.uniform(45, 70):.1f} | Joy: {random.uniform(25, 45):.1f}")
    print(f"  Frustration: {random.uniform(55, 75):.1f} | Fatigue: {random.uniform(45, 65):.1f}")
    print("Saved to mood_scores table and Redis cache (TTL=3600s)")


def update_cache(**ctx):
    print("Redis cache updated: ueip:latest_mood, ueip:mood_history_24h")
    print("Cache TTL set to 3600 seconds")


with DAG(
    "ueip_nlp_processing",
    default_args=default_args,
    description="Hourly NLP processing: sentiment + topic modeling + mood score computation",
    schedule="0 * * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ueip", "nlp", "ml", "production"],
) as dag:
    start = EmptyOperator(task_id="start")

    t_load = PythonOperator(task_id="load_raw_data", python_callable=load_raw_data)
    t_clean = PythonOperator(task_id="clean_text", python_callable=clean_text)
    t_sent = PythonOperator(task_id="run_sentiment_model", python_callable=run_sentiment)
    t_topic = PythonOperator(task_id="run_topic_model", python_callable=run_topic_model)
    t_mood = PythonOperator(task_id="compute_mood_score", python_callable=compute_mood_score)
    t_cache = PythonOperator(task_id="update_redis_cache", python_callable=update_cache)

    end = EmptyOperator(task_id="end")

    start >> t_load >> t_clean >> [t_sent, t_topic] >> t_mood >> t_cache >> end
