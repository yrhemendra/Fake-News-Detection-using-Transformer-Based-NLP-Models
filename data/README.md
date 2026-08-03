# Data Folder

This project uses the **Fake and Real News Dataset** from Kaggle:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

## Setup

1. Download `Fake.csv` and `True.csv` from the link above.
2. Place both files directly inside this `data/` folder:

```text
data/
├── Fake.csv
├── True.csv
└── README.md
```

3. Run the preprocessing script from the project root:

```bash
python src/data_preprocessing.py
```

This will generate:
- `data/cleaned_data.csv` — combined, cleaned, labeled dataset
- `data/train.csv` — training split
- `data/test.csv` — test split

## Note

Raw and processed CSVs are excluded from version control via `.gitignore` to keep
the repository lightweight. Only this README is tracked in `data/`.
