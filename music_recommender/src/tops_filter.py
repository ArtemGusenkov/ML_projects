import os

from pyspark.sql import functions as F


def top_250_tracks(spark):
    if os.path.exists(r"..\data\rec_files\top250_df.csv"):
        top250_df = (
            spark.read.option("Header", True).csv(r"..\data\rec_files\top250_df.csv")
        ).toPandas()
    else:
        data1 = spark.read.option("Header", True).csv(
            r"..\data\preprocessed\artists_songs_titles.csv"
        )

        data2 = spark.read.option("Header", True).csv(
            r"..\data\preprocessed\users_profiles.csv"
        )
        data2 = (
            data2.groupBy("song_id")
            .agg(F.sum("play_count").alias("count_per_song"))
            .orderBy(F.col("count_per_song").desc())
            .limit(250)
        )

        top250_df = (
            data2.join(
                data1.dropDuplicates(["song_id"]),
                on="song_id",
                how="left",
            )
            .select("artist", "title", "count_per_song")
            .orderBy(F.col("count_per_song").desc())
            .toPandas()
        )
        top250_df.to_csv(r"..\data\rec_files\top250_df.csv", header=True, index=None)
    return top250_df


def top_100_in_genre(spark, genre):
    if os.path.exists(rf"..\data\rec_files\top_100_in_{genre}.csv"):
        top100_df = (
            spark.read.option("Header", True).csv(
                rf"..\data\rec_files\top_100_in_{genre}.csv"
            )
        ).toPandas()
    else:
        data1 = (
            spark.read.option("Header", True)
            .csv(r"..\data\preprocessed\songs_genres.csv")
            .filter(F.lower(F.col("majority_genre")) == genre)
        )

        data2 = spark.read.option("Header", True).csv(
            r"..\data\preprocessed\artists_songs_titles.csv"
        )

        data3 = (
            spark.read.option("Header", True)
            .csv(r"..\data\preprocessed\users_profiles.csv")
            .groupBy("song_id")
            .agg(F.sum("play_count").alias("count_per_song"))
            .orderBy(F.col("count_per_song").desc())
        )

        top100_df = data1.join(
            data2.dropDuplicates(["song_id"]),
            on="track_id",
            how="left",
        ).select("song_id", "artist", "title", "majority_genre")

        top100_df = (
            top100_df.join(
                data3,
                on="song_id",
                how="left",
            )
            .select("artist", "title", "count_per_song", "majority_genre")
            .orderBy(F.col("count_per_song").desc())
            .limit(100)
            .toPandas()
        )
        top100_df.to_csv(
            rf"..\data\rec_files\top_100_in_{genre}.csv", header=True, index=None
        )
    return top100_df
