import pandas as pd
from scipy.sparse import coo_matrix, save_npz


def create_user_songs_counts_sparce_mx():
    path = r"..\data\preprocessed\users_profiles.csv"
    df = pd.read_csv(path)

    user_codes, users = pd.factorize(df["user_id"])
    song_codes, songs = pd.factorize(df["song_id"])

    matrix = coo_matrix(
        (
            df["play_count"].to_numpy(),
            (user_codes, song_codes),
        ),
        shape=(len(users), len(songs)),
    ).tocsr()

    save_npz(r"..\data\preprocessed\matrix_user_song_count.npz", matrix)
    pd.DataFrame({"user_id": users}).to_csv(
        r"..\data\preprocessed\users.csv", index=False
    )
    pd.DataFrame({"song_id": songs}).to_csv(
        r"..\data\preprocessed\songs.csv", index=False
    )
    print("файл сохранен: matrix_user_song_count и индексы (users, songs)")


def create_song_words_count_sparce_mx():
    path = r"..\data\preprocessed\words_counts.csv"
    df = pd.read_csv(
        path,
        sep=",",
        header=None,
        names=["track_id", "mxm_track_id", "word_id", "count"],
    )
    tracks_codes, tracks_ids = pd.factorize(df["track_id"])
    words_codes, words_ids = pd.factorize(df["word_id"])

    matrix = coo_matrix(
        (
            df["count"].to_numpy(),
            (tracks_codes, words_codes),
        ),
        shape=(len(tracks_ids), len(words_ids)),
    ).tocsr()

    save_npz(r"..\data\preprocessed\matrix_song_words_count.npz", matrix)
    pd.DataFrame({"tracs_id": tracks_ids}).to_csv(
        r"..\data\preprocessed\words_track_ids.csv", index=False
    )
    pd.DataFrame({"words_ids": words_ids}).to_csv(
        r"..\data\preprocessed\words_words_ids.csv", index=False
    )
    print(
        "файл сохранен: matrix_song_words_count и индексы (words_track_ids, words_words_ids)"
    )
