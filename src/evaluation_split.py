"""
evaluation_split.py

Purpose:
- Create train/test splits for offline evaluation
- Leave-one-out split based on temporal order
"""

import pandas as pd


def leave_one_out_split(ratings_df):
    """
    Perform leave-one-out split per user using the most recent interaction.

    Parameters
    ----------
    ratings_df : pd.DataFrame
        User-item interaction data with timestamps.

    Returns
    -------
    train_df : pd.DataFrame
        Training interactions.
    test_df : pd.DataFrame
        Test interactions (one per user).
    """

    # Sort interactions by time
    ratings_df = ratings_df.sort_values(["userId", "timestamp"])

    train_rows = []
    test_rows = []

    for user_id, user_data in ratings_df.groupby("userId"):
        if len(user_data) < 2:
            continue  # skip users with insufficient history

        train_rows.append(user_data.iloc[:-1])
        test_rows.append(user_data.iloc[-1:])

    train_df = pd.concat(train_rows).reset_index(drop=True)
    test_df = pd.concat(test_rows).reset_index(drop=True)

    return train_df, test_df


if __name__ == "__main__":
    from data_loader import load_movielens_1m

    DATA_PATH = "data/movielens_1m"

    ratings_df, _ = load_movielens_1m(DATA_PATH)

    train_df, test_df = leave_one_out_split(ratings_df)

    print("Train interactions:", len(train_df))
    print("Test interactions :", len(test_df))
    print("Unique test users :", test_df['userId'].nunique())

    print("\nTrain sample:")
    print(train_df.head())

    print("\nTest sample:")
    print(test_df.head())
