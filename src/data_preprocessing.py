"""
data_preprocessing.py

Loads the raw Fake.csv / True.csv files, cleans and normalizes the text,
labels the classes, and produces train/test splits used by every model
in this project.

Usage:
    python src/data_preprocessing.py
"""

import os
import re
import string

import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def _ensure_nltk_resources():
    for resource in ["stopwords"]:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def load_raw_data(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Load Fake.csv and True.csv, label them, and combine into one DataFrame."""
    fake_path = os.path.join(data_dir, "Fake.csv")
    true_path = os.path.join(data_dir, "True.csv")

    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        raise FileNotFoundError(
            "Fake.csv / True.csv not found in data/. "
            "Download the dataset from Kaggle and place both files in data/. "
            "See data/README.md for details."
        )

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 0  # Fake
    true_df["label"] = 1  # Real

    df = pd.concat([fake_df, true_df], axis=0, ignore_index=True)

    # Combine title + text if both columns exist, otherwise fall back to whatever text column is present
    if "title" in df.columns and "text" in df.columns:
        df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    elif "text" in df.columns:
        df["content"] = df["text"].fillna("")
    else:
        raise ValueError("Expected a 'text' (and optionally 'title') column in the dataset.")

    df = df[["content", "label"]].dropna().reset_index(drop=True)
    return df


def clean_text(text: str, stop_words: set) -> str:
    """Lowercase, strip URLs/punctuation/numbers, and remove stopwords."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [w for w in text.split() if w not in stop_words and len(w) > 1]
    return " ".join(tokens)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    _ensure_nltk_resources()
    stop_words = set(stopwords.words("english"))

    df = df.copy()
    df["clean_text"] = df["content"].apply(lambda x: clean_text(str(x), stop_words))
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


def split_and_save(df: pd.DataFrame, data_dir: str = DATA_DIR):
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    df.to_csv(os.path.join(data_dir, "cleaned_data.csv"), index=False)
    train_df.to_csv(os.path.join(data_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(data_dir, "test.csv"), index=False)

    print(f"Total samples: {len(df)}")
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples:  {len(test_df)}")
    print(f"Class balance (full set):\n{df['label'].value_counts(normalize=True)}")


def main():
    print("Loading raw data...")
    df = load_raw_data()

    print("Cleaning text...")
    df = preprocess(df)

    print("Splitting into train/test and saving...")
    split_and_save(df)

    print("Done. Files written to data/cleaned_data.csv, data/train.csv, data/test.csv")


if __name__ == "__main__":
    main()
