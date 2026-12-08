import os

import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from pyspark.sql import functions as F
from scipy.sparse import csr_matrix, load_npz
from sklearn.model_selection import train_test_split


def train_song_rec_als(test_size_fro_req=0.2, random_state=0):
    if random_state != None:
        np.random.seed(random_state)
    user_matrix = load_npz(r"..\data\preprocessed\matrix_user_song_count.npz")
    X_train, X_test = train_test_split(
        user_matrix, test_size=0.2, random_state=random_state
    )
    X_test_for_pred = X_test.tolil(copy=True)
    X_test_for_qlty = csr_matrix(X_test.shape, dtype=int)
    for i in range(X_test.shape[0]):
        rows, cols = X_test[i, :].nonzero()
        next_songs = np.random.choice(
            cols, int(len(cols) * test_size_fro_req), replace=False
        )
        X_test_for_pred[i, next_songs] = 0
        X_test_for_qlty[i, next_songs] = X_test[i, next_songs]

    X_test_for_pred = X_test_for_pred.tocsr()
    X_test_for_pred.eliminate_zeros()

    als = AlternatingLeastSquares(random_state=0)
    als.fit(X_train)
    als.save(r"..\model\als_songs_model.npz")

    return als, [X_test_for_pred, X_test_for_qlty]


def test_set_prep(test_size_fro_req=0.2, random_state=0):
    if random_state != None:
        np.random.seed(random_state)
    user_matrix = load_npz(r"..\data\preprocessed\matrix_user_song_count.npz")
    _, X_test = train_test_split(user_matrix, test_size=0.2, random_state=random_state)
    X_test_for_pred = X_test.tolil(copy=True)
    X_test_for_qlty = csr_matrix(X_test.shape, dtype=int)
    for i in range(X_test.shape[0]):
        _, cols = X_test[i, :].nonzero()
        next_songs = np.random.choice(
            cols, int(len(cols) * test_size_fro_req), replace=False
        )
        X_test_for_pred[i, next_songs] = 0
        X_test_for_qlty[i, next_songs] = X_test[i, next_songs]

    X_test_for_pred = X_test_for_pred.tocsr()
    X_test_for_pred.eliminate_zeros()

    return [X_test_for_pred, X_test_for_qlty]


def rec_for_user(spark, user_id, n=10):
    users_ids = pd.read_csv(r"..\data\preprocessed\users.csv", sep=";")
    user_idx = users_ids[users_ids["user_id"] == user_id].index[0]

    user_matrix = load_npz(r"..\data\preprocessed\matrix_user_song_count.npz")

    if os.path.exists(r"..\model\als_songs_model.npz"):
        als = AlternatingLeastSquares.load(r"..\model\als_songs_model.npz")
    else:
        als, _ = train_song_rec_als()

    idx, scores = als.recommend(
        userid=0,
        user_items=user_matrix[user_idx],
        N=n,
        filter_already_liked_items=True,
        recalculate_user=True,
    )

    songs_ids = pd.read_csv(r"..\data\preprocessed\songs.csv", sep=";")
    user_songs = songs_ids.iloc[idx]
    # us = [i[0] for i in user_songs.values.tolist()]

    rec_usr = {"track_id": idx, "score": scores}
    rec_usr = pd.DataFrame(
        rec_usr["score"], index=rec_usr["track_id"], columns=["score"]
    )
    rec_usr["song_id"] = user_songs
    rec_usr = rec_usr.reset_index(drop=True)
    rec_usr = spark.createDataFrame(rec_usr)

    data1 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\songs_genres.csv"
    )

    data2 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\artists_songs_titles.csv"
    )

    user_top10_df = (
        rec_usr.join(
            data2,
            on="song_id",
            how="left",
        )
        .join(
            data1,
            on="track_id",
            how="left",
        )
        .select("score", "artist", "title", "majority_genre")
        .orderBy(F.col("score").desc())
        .toPandas()
    )

    return user_top10_df


def get_user_tracks(spark, user_id):
    users_ids = pd.read_csv(r"..\data\preprocessed\users.csv", sep=";")
    user_idx = users_ids[users_ids["user_id"] == user_id].index[0]

    user_matrix = load_npz(r"..\data\preprocessed\matrix_user_song_count.npz")
    songs_idx = user_matrix[user_idx].indices

    songs_ids = pd.read_csv(r"..\data\preprocessed\songs.csv", sep=";")
    user_songs = songs_ids.iloc[songs_idx]
    us = [i[0] for i in user_songs.values.tolist()]

    data1 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\songs_genres.csv"
    )

    data2 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\artists_songs_titles.csv"
    )

    user_tracks_df = (
        data2.join(
            data1,
            on="track_id",
            how="left",
        )
        .filter(F.col("song_id").isin(us))
        .select("artist", "title", "majority_genre")
        .toPandas()
    )

    return user_tracks_df


def find_similar_songs(spark, song_id, n=10):
    songs_ids_list = pd.read_csv(r"..\data\preprocessed\songs.csv", sep=";")
    song_idx = songs_ids_list[songs_ids_list["song_id"] == song_id].index[0]

    if os.path.exists(r"..\model\als_songs_model.npz"):
        als = AlternatingLeastSquares.load(r"..\model\als_songs_model.npz")
    else:
        als, _ = train_song_rec_als()

    songs_ids, scores = als.similar_items(itemid=song_idx, N=n + 1)

    rec_songs = {"track_id": songs_ids, "score": scores}
    rec_songs = pd.DataFrame(
        rec_songs["score"], index=rec_songs["track_id"], columns=["score"]
    )
    rec_songs = rec_songs[rec_songs.index != song_idx]

    similar_songs = songs_ids_list.iloc[songs_ids]
    rec_songs["song_id"] = similar_songs
    rec_songs = rec_songs.reset_index(drop=True)
    rec_songs = spark.createDataFrame(rec_songs)

    data1 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\songs_genres.csv"
    )

    data2 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\artists_songs_titles.csv"
    )

    similar_songs_top10_df = (
        rec_songs.join(
            data2,
            on="song_id",
            how="left",
        )
        .join(
            data1,
            on="track_id",
            how="left",
        )
        .select("score", "artist", "title", "majority_genre")
        .orderBy(F.col("score").desc())
        .toPandas()
    )

    return similar_songs_top10_df


def find_track_by_id(spark, song_id):
    songs_ids_list = pd.read_csv(r"..\data\preprocessed\songs.csv", sep=";")
    song_idx = songs_ids_list[songs_ids_list["song_id"] == song_id]

    song_idx = song_idx.reset_index(drop=True)
    song_idx = spark.createDataFrame(song_idx)

    data1 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\songs_genres.csv"
    )

    data2 = spark.read.option("Header", True).csv(
        r"..\data\preprocessed\artists_songs_titles.csv"
    )

    song_ = (
        song_idx.join(
            data2,
            on="song_id",
            how="left",
        )
        .join(
            data1,
            on="track_id",
            how="left",
        )
        .select("song_id", "artist", "title", "majority_genre")
        .toPandas()
    )

    return song_
