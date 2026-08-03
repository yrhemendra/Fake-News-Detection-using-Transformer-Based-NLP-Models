"""
predict.py

Run inference on a single piece of text using either a saved classical ML
model (Logistic Regression / Random Forest) or the fine-tuned BERT model.

Usage:
    python src/predict.py --model bert --text "Breaking: scientists discover..."
    python src/predict.py --model logistic_regression --text "..."
    python src/predict.py --model random_forest --text "..."
"""

import argparse
import os

import joblib

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
LABELS = {0: "Fake", 1: "Real"}


def predict_ml(model_name: str, text: str):
    from data_preprocessing import clean_text
    import nltk
    from nltk.corpus import stopwords

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    stop_words = set(stopwords.words("english"))
    cleaned = clean_text(text, stop_words)

    vectorizer = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    model = joblib.load(os.path.join(MODELS_DIR, f"{model_name}.joblib"))

    features = vectorizer.transform([cleaned])
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0][pred] if hasattr(model, "predict_proba") else None

    return LABELS[pred], proba


def predict_bert(text: str):
    import torch
    from transformers import BertTokenizerFast, BertForSequenceClassification

    model_dir = os.path.join(MODELS_DIR, "bert_fake_news")
    tokenizer = BertTokenizerFast.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    inputs = tokenizer(
        text, truncation=True, padding="max_length", max_length=256, return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred = int(torch.argmax(probs).item())
        confidence = float(probs[pred].item())

    return LABELS[pred], confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["logistic_regression", "random_forest", "bert"],
        required=True,
        help="Which trained model to use for prediction.",
    )
    parser.add_argument("--text", required=True, help="News article text to classify.")
    args = parser.parse_args()

    if args.model == "bert":
        label, confidence = predict_bert(args.text)
    else:
        label, confidence = predict_ml(args.model, args.text)

    print(f"\nModel: {args.model}")
    print(f"Prediction: {label}")
    if confidence is not None:
        print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
