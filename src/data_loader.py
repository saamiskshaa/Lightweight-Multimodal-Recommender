"""
data_loader.py

Purpose:
- Load MovieLens 1M dataset
- Prepare ratings and movie metadata
- Print basic dataset statistics
"""

import os
import pandas as pd


def load_movielens_1m(data_path):
    """
    Load MovieLens 1M ratings and movies data.

    Parameters
    ----------
    data_path : str
        Path to MovieLens 1M directory.

    Returns
    -------
    ratings : pd.DataFrame
        User-item interaction data.
    movies : pd.DataFrame
        Item metadata (movie titles and genres).
    """

    ratings_file = os.path.join(data_path, "ratings.dat")
    movies_file = os.path.join(data_path, "movies.dat")

    if not os.path.exists(ratings_file):
        raise FileNotFoundError(f"ratings.dat not found at {ratings_file}")

    if not os.path.exists(movies_file):
        raise FileNotFoundError(f"movies.dat not found at {movies_file}")

    ratings = pd.read_csv(
        ratings_file,
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"]
    )

    movies = pd.read_csv(
        movies_file,
        sep="::",
        engine="python",
        names=["movieId", "title", "genres"],
        encoding= "latin-1"
    )

    return ratings, movies


def print_dataset_statistics(ratings, movies):
    """
    Print basic statistics of the MovieLens dataset.
    """

    num_users = ratings["userId"].nunique()
    num_items = ratings["movieId"].nunique()
    num_ratings = len(ratings)

    print("=== MovieLens 1M Dataset Statistics ===")
    print(f"Number of users      : {num_users}")
    print(f"Number of items      : {num_items}")
    print(f"Number of ratings    : {num_ratings}")
    print(f"Average ratings/user : {num_ratings / num_users:.2f}")
    print(f"Average ratings/item : {num_ratings / num_items:.2f}")
    print("======================================")


if __name__ == "__main__":
    DATA_PATH = "data/movielens_1m"

    ratings_df, movies_df = load_movielens_1m(DATA_PATH)

    print_dataset_statistics(ratings_df, movies_df)

    print("\nRatings sample:")
    print(ratings_df.head())

    print("\nMovies sample:")
    print(movies_df.head())
