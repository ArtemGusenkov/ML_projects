import sys

import pandas as pd

import collections_filter as col_f
import recomender as rec_s
import spark_conn as sp_c
import tops_filter as tp_f


def top_250_songs_main():
    spark = sp_c.create_spark()
    df = tp_f.top_250_tracks(spark)
    sp_c.close_spark(spark)
    return df


def top_100_songs_in_genre(genre):
    spark = sp_c.create_spark()
    df = tp_f.top_100_in_genre(spark, genre)
    sp_c.close_spark(spark)
    return df


def collection_1(key_word):
    """
    подборка песен с выбранным словом в тексте
    """
    spark = sp_c.create_spark()
    df = col_f.collection_by_word_counts(spark, key_word)
    sp_c.close_spark(spark)
    return df


def collection_2(key_word):
    """
    подборка песен с похожими на выбранное слово в тексте
    """
    spark = sp_c.create_spark()
    df = col_f.collection_by_word_simularity(spark, key_word)
    sp_c.close_spark(spark)
    return df


def rec_for_user(user_id):
    spark = sp_c.create_spark()
    df = rec_s.rec_for_user(spark, user_id)
    sp_c.close_spark(spark)
    return df


def rec_for_song(song_id):
    spark = sp_c.create_spark()
    df = rec_s.find_similar_songs(spark, song_id)
    sp_c.close_spark(spark)
    return df


def main():
    if len(sys.argv) < 2:
        raise ValueError("Не передано названия ни одной функции")
    elif len(sys.argv) == 2:
        if sys.argv[-1] == "top 250":
            df = top_250_songs_main()
            print(df.head(5))
            print(df.tail(5))
        else:
            raise ValueError("неправильный ввод")
    elif len(sys.argv) == 3:
        if sys.argv[-2] == "top 100":
            genres = [
                "blues",
                "country",
                "electronic",
                "folk",
                "jazz",
                "latin",
                "metal",
                "new age",
                "pop",
                "punk",
                "rap",
                "Reggae",
                "rnb",
                "rock",
                "world",
            ]
            if sys.argv[-1].lower() in genres:
                df = top_100_songs_in_genre(sys.argv[-1])
                print(df.head(5))
                print(df.tail(5))
            else:
                raise ValueError("введен неправильный жанр")
        elif sys.argv[-2] in ["collection_1", "collection_2"]:
            words_ids = pd.read_csv(
                r"..\data\preprocessed\words_words_ids.csv", sep=";"
            )
            if sys.argv[-1] in words_ids.values:
                if sys.argv[-2] == "collection_1":
                    df = collection_1(sys.argv[-1])
                    print(df.head(10))
                elif sys.argv[-2] == "collection_2":
                    df = collection_2(sys.argv[-1])
                    print(df.head(10))
            else:
                raise ValueError("передано неправильное слово")
        elif sys.argv[-2] == "recommends for user":
            users_ids = pd.read_csv(r"..\data\preprocessed\users.csv", sep=";")
            if sys.argv[-1] in users_ids.values:
                df = rec_for_user(sys.argv[-1])
                print(df.head(10).to_string())
            else:
                raise ValueError("неправильный индекс пользователя")
        elif sys.argv[-2] == "recommends for song":
            songs_ids_list = pd.read_csv(r"..\data\preprocessed\songs.csv", sep=";")
            if sys.argv[-1] in songs_ids_list.values:
                df = rec_for_song(sys.argv[-1])
                print(df.head(10).to_string())
                print("y")
            else:
                raise ValueError("неправильный индекс песни")
        else:
            raise ValueError("неправильный ввод")
    else:
        raise ValueError("неправильный ввод")


if __name__ == "__main__":
    main()
