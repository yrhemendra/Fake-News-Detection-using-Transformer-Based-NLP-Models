"""
train_bert.py

Fine-tunes a bert-base-uncased model for binary fake/real news classification
using HuggingFace Transformers + PyTorch.

Usage:
    python src/train_bert.py --epochs 3 --batch_size 16
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from evaluate import full_evaluation

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
RANDOM_STATE = 42


class NewsDataset(Dataset):
    """Wraps tokenized text + labels for use with the HuggingFace Trainer."""

    def __init__(self, texts, labels, tokenizer, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def load_splits():
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            "train.csv / test.csv not found. Run `python src/data_preprocessing.py` first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # BERT has its own subword tokenizer, so use the lightly-cleaned original
    # content rather than the stopword-stripped version used for TF-IDF.
    text_col = "content" if "content" in train_df.columns else "clean_text"
    train_df[text_col] = train_df[text_col].fillna("")
    test_df[text_col] = test_df[text_col].fillna("")

    return train_df, test_df, text_col


def compute_metrics_for_trainer(eval_pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "f1": f1_score(labels, preds),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(MODELS_DIR, exist_ok=True)
    output_dir = os.path.join(MODELS_DIR, "bert_fake_news")

    print("Loading train/test splits...")
    train_df, test_df, text_col = load_splits()

    print(f"Loading tokenizer and model: {MODEL_NAME}")
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    print("Tokenizing datasets...")
    train_dataset = NewsDataset(train_df[text_col], train_df["label"], tokenizer)
    test_dataset = NewsDataset(test_df[text_col], test_df["label"], tokenizer)

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=50,
        report_to=[],
        seed=RANDOM_STATE,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics_for_trainer,
    )

    print("Starting fine-tuning...")
    trainer.train()

    print("Evaluating on test set...")
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    full_evaluation(test_df["label"], preds, "BERT")

    print(f"Saving fine-tuned model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("Done.")


if __name__ == "__main__":
    main()
