import json
import tempfile
import unittest
from pathlib import Path

from pyspark.sql import SparkSession
from etl import run


class LakeTest(unittest.TestCase):
    def test_overlapping_output(self):
        with self.assertRaises(ValueError):
            run(None, "s3a://music/raw", "s3a://music/raw/processed")

    def test_snapshot(self):
        spark = (SparkSession.builder.master("local[2]").appName("lake-test")
                 .config("spark.ui.enabled", "false")
                 .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        self.addCleanup(spark.stop)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(path, rows):
                target = root / "raw" / path
                target.parent.mkdir(parents=True)
                target.write_text("".join(json.dumps(row) + "\n" for row in rows))

            song = dict(artist_id="A", artist_name="Band", year=2019, duration=42.5,
                        artist_location="BR", artist_latitude=1.0, artist_longitude=2.0)
            write("song_data/a/b/c/catalog.json", [
                dict(song, title=name, song_id=str(i))
                for i, name in enumerate(["One", "Two", "Two"])
            ])
            event = dict(artist="Band", userId="7", sessionId=1, userAgent="browser",
                         location="BR", firstName="A", lastName="B", gender="F")
            write("log_data/2020/01/events.json", [
                dict(event, page=page, song=name, ts=1577836799999+i, level=level)
                for i, (page, name, level) in enumerate([
                    ("NextSong", "One", "free"), ("NextSong", "Two", "free"),
                    ("NextSong", "Unknown", "paid"), ("Home", "One", "free")])
            ])
            run(spark, str(root / "raw"), str(root / "lake"))
            def table(name):
                return spark.read.parquet(str(root / "lake" / (name + "_table")))

            facts = table("songplays").orderBy("start_time").collect()
            self.assertEqual([r.song_id for r in facts], ["0", None, None])
            self.assertEqual([(r.year, r.month) for r in facts], [(2019, 12), (2020, 1), (2020, 1)])
            self.assertEqual([r.level for r in table("users").collect()], ["paid"])
            self.assertEqual(table("time").count(), 3)
            self.assertEqual(table("artists").count(), 1)
            self.assertEqual(table("songs").count(), 3)
