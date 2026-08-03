"""
train_ml_models.py

Trains classical ML baselines (Logistic Regression, Random Forest) on
TF-IDF features and evaluates them against the held-out test set.

Usage:
    python src/train_ml_models.py
"""

import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from evaluate import full_evaluation

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RANDOM_STATE = 42


def load_splits():
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            "train.csv / test.csv not found. Run `python src/data_preprocessing.py` first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Guard against NaNs introduced by CSV round-tripping
    train_df["clean_text"] = train_df["clean_text"].fillna("")
    test_df["clean_text"] = test_df["clean_text"].fillna("")

    return train_df, test_df


def build_tfidf(train_texts, test_texts, max_features: int = 50000):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return vectorizer, X_train, X_test


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading train/test splits...")
    train_df, test_df = load_splits()

    print("Building TF-IDF features...")
    vectorizer, X_train, X_test = build_tfidf(train_df["clean_text"], test_df["clean_text"])
    y_train, y_test = train_df["label"], test_df["label"]

    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))

    # --- Logistic Regression ---
    print("\nTraining Logistic Regression...")
    lr_model = train_logistic_regression(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    full_evaluation(y_test, lr_preds, "Logistic Regression")
    joblib.dump(lr_model, os.path.join(MODELS_DIR, "logistic_regression.joblib"))

    # --- Random Forest ---
    print("\nTraining Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    full_evaluation(y_test, rf_preds, "Random Forest")
    joblib.dump(rf_model, os.path.join(MODELS_DIR, "random_forest.joblib"))

    print("\nAll classical ML models trained and saved to models/.")


if __name__ == "__main__":
    main()
