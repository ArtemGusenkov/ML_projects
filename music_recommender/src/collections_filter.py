import gensim.downloader as api
import pandas as pd
from pyspark.sql import functions as F

DATA_PATH = r"..\data\preprocessed"


def collection_by_word_counts(spark, key_word, count_threshold=5):
    data1 = (
        spark.read.option("Header", False)
        .csv(rf"{DATA_PATH}\words_counts.csv")
        .toDF("track_id", "mxm_track_id", "word_id", "count")
        .filter(
            (F.lower(F.col("word_id") == key_word.lower()))
            & (F.col("count") >= count_threshold)
        )
        .orderBy(F.col("count").desc())
    )

    data2 = (
        spark.read.option("Header", True).csv(rf"{DATA_PATH}\artists_songs_titles.csv")
    ).dropDuplicates(["song_id"])

    data3 = (
        spark.read.option("Header", True)
        .csv(rf"{DATA_PATH}\users_profiles.csv")
        .groupBy("song_id")
        .agg(F.sum("play_count").alias("count_per_song"))
        .orderBy(F.col("count_per_song").desc())
    )

    coll50_df = data1.join(
        data2,
        on="track_id",
        how="left",
    ).select("song_id", "artist", "title", "word_id", "count")

    coll50_df = (
        coll50_df.join(
            data3,
            on="song_id",
            how="left",
        )
        .select("artist", "title", "count_per_song", "word_id", "count")
        .orderBy(F.col("count_per_song").desc())
        .limit(50)
        .toPandas()
    )
    return coll50_df


def collection_by_word_simularity(
    spark, key_word, count_threshold=5, n_similar_words=10
):

    key_word = key_word.lower()
    model = api.load("glove-wiki-gigaword-50")

    words_ids = pd.read_csv(rf"{DATA_PATH}\words_words_ids.csv", sep=";").values
    words_ids = [i[0] for i in words_ids]
    scores = [
        (candidate, float(model.similarity(key_word, candidate)))
        for candidate in words_ids
        if candidate in model
    ]
    srt_words = sorted(scores, key=lambda x: x[1], reverse=True)[:n_similar_words]
    similar_words = [i[0] for i in srt_words]

    data1 = (
        spark.read.option("Header", False)
        .csv(rf"{DATA_PATH}\words_counts.csv")
        .toDF("track_id", "mxm_track_id", "word_id", "count")
        .filter(
            (F.lower(F.col("word_id").isin(similar_words)))
            & (F.col("count") >= count_threshold)
        )
        .orderBy(F.col("count").desc())
    )

    data2 = (
        spark.read.option("Header", True).csv(rf"{DATA_PATH}\artists_songs_titles.csv")
    ).dropDuplicates(["song_id"])

    data3 = (
        spark.read.option("Header", True)
        .csv(rf"{DATA_PATH}\users_profiles.csv")
        .groupBy("song_id")
        .agg(F.sum("play_count").alias("count_per_song"))
        .orderBy(F.col("count_per_song").desc())
    )

    coll50_df = data1.join(
        data2,
        on="track_id",
        how="left",
    ).select("song_id", "artist", "title", "word_id", "count")

    coll50_df = (
        coll50_df.join(
            data3,
            on="song_id",
            how="left",
        )
        .select("artist", "title", "count_per_song", "word_id", "count")
        .orderBy(F.col("count_per_song").desc())
        .limit(50)
        .toPandas()
    )
    return coll50_df
