# Fake News Detection using Transformer-Based NLP Models

A Natural Language Processing project that classifies news articles as **Fake** or **Real** using both traditional Machine Learning models and Transformer-based Deep Learning models.

---

## Overview

This project compares classical machine learning algorithms with state-of-the-art Transformer models for fake news detection.

**Models Implemented:**
- Logistic Regression
- Random Forest
- BERT (`bert-base-uncased`)

The objective is to evaluate how Transformer architectures outperform traditional machine learning approaches on textual classification tasks.

---

## Features

- Data Cleaning
- Text Preprocessing
- Tokenization
- BERT Fine-tuning
- Performance Comparison
- Confusion Matrix
- Precision, Recall, F1 Score, Accuracy

---

## Dataset

**Dataset:** [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (Kaggle)

**Total Samples:** ≈44,000 news articles
**Classes:** Fake, Real

Download `Fake.csv` and `True.csv` from Kaggle and place them inside the `data/` folder. See `data/README.md` for details.

---

## Tech Stack

- Python
- PyTorch
- Transformers (HuggingFace)
- Scikit-learn
- Pandas / NumPy
- Matplotlib / Seaborn
- NLTK

---

## Project Structure

```text
fake-news-detection/
├── data/                     # Place Fake.csv and True.csv here
│   └── README.md
├── notebooks/
│   └── EDA.ipynb             # Exploratory Data Analysis
├── models/                   # Saved trained models (created at runtime)
├── results/                  # Confusion matrices, metric reports
├── src/
│   ├── data_preprocessing.py # Cleaning, tokenizing, train/test split
│   ├── train_ml_models.py    # Logistic Regression + Random Forest (TF-IDF)
│   ├── train_bert.py         # BERT fine-tuning
│   ├── evaluate.py           # Shared evaluation / plotting utilities
│   └── predict.py            # Run inference with saved models
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add the dataset
Place `Fake.csv` and `True.csv` inside `data/` (see `data/README.md`).

### 3. Preprocess the data
```bash
python src/data_preprocessing.py
```
This creates `data/cleaned_data.csv` and `data/train.csv` / `data/test.csv`.

### 4. Train classical ML models
```bash
python src/train_ml_models.py
```
Trains Logistic Regression and Random Forest on TF-IDF features, saves models to `models/`, and writes metrics + confusion matrices to `results/`.

### 5. Fine-tune BERT
```bash
python src/train_bert.py
```
Fine-tunes `bert-base-uncased` for binary classification and saves the model to `models/bert_fake_news/`.

### 6. Run predictions
```bash
python src/predict.py --model bert --text "Your news article text here"
```

---

## Results

| Model | Accuracy |
|--------|----------|
| Logistic Regression | 89% |
| Random Forest | 90% |
| BERT | 92% |

*(Your actual numbers will depend on preprocessing choices, random seed, and training epochs — re-run the scripts above to reproduce/update this table.)*

---

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## Future Improvements

- RoBERTa
- DistilBERT
- Explainable AI (SHAP / LIME)
- Deployment using Streamlit
- Multilingual Fake News Detection

---

## Author

**Hemendra Solanki**
M.Tech CSE, NIT Patna
