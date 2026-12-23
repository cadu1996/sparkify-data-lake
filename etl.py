"""Build a full snapshot of Sparkify listening activity in Parquet."""

import argparse
from urllib.parse import urlsplit

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def create_spark_session():
    return (SparkSession.builder.appName("Sparkify")
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate())


def process_song_data(spark, input_data, output_data):
    catalog = spark.read.json(input_data + "song_data/*/*/*/*.json")
    songs = catalog.select(
        "song_id", "title", "artist_id", "year", "duration", "artist_name"
    ).distinct()
    songs.write.partitionBy("year", "artist_id").parquet(
        output_data + "songs_table", mode="overwrite"
    )
    artists = catalog.select(
        "artist_id", F.col("artist_name").alias("name"),
        F.col("artist_location").alias("location"),
        F.col("artist_latitude").alias("latitude"),
        F.col("artist_longitude").alias("longitude"),
    ).distinct()
    artists.write.parquet(output_data + "artists_table", mode="overwrite")


def process_log_data(spark, input_data, output_data):
    events = spark.read.json(input_data + "log_data/*/*/*.json")
    plays = (events.filter((F.col("page") == "NextSong") & F.col("ts").isNotNull())
             .withColumn("start_time", F.timestamp_millis(F.col("ts").cast("long"))))
    latest = Window.partitionBy("userId").orderBy(
        F.desc("ts"), F.desc("sessionId"), F.desc("level")
    )
    users = (plays.filter(F.trim(F.col("userId")) != "")
             .withColumn("rn", F.row_number().over(latest)).filter("rn = 1")
             .selectExpr("userId AS user_id", "firstName AS first_name",
                         "lastName AS last_name", "gender", "level"))
    users.write.parquet(output_data + "users_table", mode="overwrite")
    times = plays.select(
        "start_time", F.hour("start_time").alias("hour"),
        F.dayofmonth("start_time").alias("day"), F.weekofyear("start_time").alias("week"),
        F.month("start_time").alias("month"), F.year("start_time").alias("year"),
        F.date_format("start_time", "E").alias("weekday"),
    ).distinct()
    times.write.partitionBy("year", "month").parquet(output_data + "time_table", mode="overwrite")

    # Never multiply plays or guess which recording an ambiguous title identifies.
    catalog = spark.read.parquet(output_data + "songs_table")
    lookup = (catalog.selectExpr("title AS song", "artist_name AS artist", "song_id", "artist_id")
              .distinct().groupBy("song", "artist")
              .agg(F.count("*").alias("matches"), F.first("song_id").alias("song_id"),
                   F.first("artist_id").alias("artist_id")).filter("matches = 1"))
    facts = plays.join(lookup, ["song", "artist"], "left").select(
        F.monotonically_increasing_id().alias("songplay_id"), "start_time",
        F.col("userId").alias("user_id"), "level", "song_id", "artist_id",
        F.col("sessionId").alias("session_id"), "location", F.col("userAgent").alias("user_agent"),
        F.year("start_time").alias("year"), F.month("start_time").alias("month"),
    )
    facts.write.partitionBy("year", "month").parquet(output_data + "songplays_table", mode="overwrite")


def run(spark, source, destination):
    source = source.rstrip("/") + "/"
    destination = destination.rstrip("/") + "/"
    if not urlsplit(destination).path.strip("/") or destination in ("./", "../"):
        raise ValueError("Choose a dedicated output directory")
    if source.startswith(destination) or destination.startswith(source):
        raise ValueError("Input and output must be separate directories")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    process_song_data(spark, source, destination)
    process_log_data(spark, source, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Root containing song_data and log_data")
    parser.add_argument("--output", required=True, help="Dedicated directory to overwrite")
    args = parser.parse_args()
    session = create_spark_session()
    try:
        run(session, args.input, args.output)
    finally:
        session.stop()
