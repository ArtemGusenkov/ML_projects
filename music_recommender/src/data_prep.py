import pandas as pd

# def word_count_in_songs_file():
#     path = r"..\data\raw\mxm_dataset_train.txt"
#     with open(path, 'r', encoding='utf-8') as f:
#         for en, i in enumerate(f):
#             if en == 8:
#                 words = f.readline()[1:].split(',')
#                 break
#             f.readline()
#     all_cols = ['track_id', 'mxm_track_id']+words
#     ss = ';'.join(words)
#     with open(r"..\data\preprocessed\list_song_words.csv", 'w+', encoding='utf-8') as sw:
#         sw.writelines(ss)
#     print('файл сохранен: list_song_words')


def create_song_words_count_csv():
    path = r"..\data\raw\mxm_dataset_train.txt"
    rows = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith("%"):
                words = line[1:].split(",")
                continue

            track_id, second_id, *pairs = line.split(",")

            for pair in pairs:
                word_id, count = pair.split(":")
                rows.append((track_id, second_id, words[int(word_id) - 1], int(count)))

    words_tb = pd.DataFrame(
        rows,
        columns=["track_id", "mxm_track_id", "word_id", "count"],
    )
    words_tb.to_csv(r"..\data\preprocessed\words_counts.csv", header=None, index=None)
    print("файл сохранен: words_counts")

    words_str = ";".join(words)
    with open(
        r"..\data\preprocessed\list_song_words.csv", "w+", encoding="utf-8"
    ) as sw:
        sw.writelines(words_str)
    print("файл сохранен: list_song_words")


def songs_genres():
    path = r"..\data\raw\p02_msd_tagtraum_cd2.cls"
    df = pd.read_csv(
        path,
        skiprows=7,
        sep="\t",
        header=None,
        names=["track_id", "majority_genre", "minority_genre"],
    )
    df.to_csv(r"..\data\preprocessed\songs_genres.csv", header=True, index=None)
    print("файл сохранен: songs_genres")


def artists_songs_titles():
    path = r"..\data\raw\p02_unique_tracks.txt"
    df = pd.read_csv(
        path,
        sep="<SEP>",
        header=None,
        names=["track_id", "song_id", "artist", "title"],
        encoding="utf-8",
        engine="python",
    )
    df.to_csv(r"..\data\preprocessed\artists_songs_titles.csv", header=True, index=None)
    print("файл сохранен: artists_songs_titles")


def users_profiles():
    path = r"..\data\raw\train_triplets.txt"
    df = pd.read_csv(
        path, sep="\t", header=None, names=["user_id", "song_id", "play_count"]
    )
    df.to_csv(r"..\data\preprocessed\users_profiles.csv", header=True, index=None)
    print("файл сохранен: users_profiles")


def main():
    create_song_words_count_csv()
    songs_genres()
    artists_songs_titles()
    users_profiles()


if __name__ == "__main__":
    main()
