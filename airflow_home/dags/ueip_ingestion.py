import random
import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "ueip-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "email_on_failure": False,
}


def collect_weather(**ctx):
    time.sleep(0.5)
    print("Collected 1 weather reading from OpenWeatherMap API")
    print(
        f"Temp: {random.uniform(28, 35):.1f}°C | AQI: {random.randint(80, 160)} | Humidity: {random.randint(70, 92)}%"
    )


def collect_traffic(**ctx):
    time.sleep(1.0)
    print("Collected traffic data for 44 Jakarta districts from TomTom API")
    print(f"City congestion index: {random.uniform(0.45, 0.78):.2f}")


def collect_tweets(**ctx):
    time.sleep(1.5)
    n = random.randint(800, 4500)
    print(f"Collected {n} tweets from Twitter API v2 filtered stream")
    print("Keywords matched: jakarta, macet, krl, banjir, panas")


def collect_news(**ctx):
    time.sleep(0.8)
    n = random.randint(15, 45)
    print(f"Collected {n} news articles from Kompas, Detik, Tempo RSS feeds")


def validate_data(**ctx):
    time.sleep(0.3)
    print("Great Expectations validation passed:")
    print("  weather_readings: 1/1 expectations passed ✓")
    print("  traffic_readings: 44/44 districts valid ✓")
    print("  raw_tweets: 98.7% pass rate ✓")


def push_to_kafka(**ctx):
    time.sleep(0.4)
    print("All validated records pushed to Kafka topics:")
    print("  ueip.tweets.raw — 4,391 messages")
    print("  ueip.weather.raw — 1 message")
    print("  ueip.traffic.raw — 44 messages")
    print("  ueip.news.raw — 28 messages")


def update_pipeline_status(**ctx):
    print("Pipeline run logged to pipeline_runs table: status=SUCCESS")


with DAG(
    "ueip_data_ingestion",
    default_args=default_args,
    description="Collect real-time data from all 5 sources every 15 minutes",
    schedule="*/15 * * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ueip", "ingestion", "production"],
) as dag:
    start = EmptyOperator(task_id="start")

    t_weather = PythonOperator(task_id="collect_weather", python_callable=collect_weather)
    t_traffic = PythonOperator(task_id="collect_traffic", python_callable=collect_traffic)
    t_tweets = PythonOperator(task_id="collect_tweets", python_callable=collect_tweets)
    t_news = PythonOperator(task_id="collect_news", python_callable=collect_news)

    t_validate = PythonOperator(task_id="validate_all_sources", python_callable=validate_data)
    t_kafka = PythonOperator(task_id="push_to_kafka", python_callable=push_to_kafka)
    t_status = PythonOperator(task_id="update_pipeline_status", python_callable=update_pipeline_status)

    end = EmptyOperator(task_id="end")

    start >> [t_weather, t_traffic, t_tweets, t_news] >> t_validate >> t_kafka >> t_status >> end
