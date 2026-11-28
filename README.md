# Fake News Detection — Naive Bayes from Scratch

A lightweight fake news classifier built **entirely from scratch** using only NumPy, Pandas, and Matplotlib — no scikit-learn.

## How It Works

The model uses a **Multinomial Naive Bayes** algorithm with Laplace smoothing:

1. Loads and labels `Fake.csv` (label: `FAKE`) and `True.csv` (label: `TRUE`)
2. Cleans text — lowercasing and stripping non-alphabetic characters
3. Counts word frequencies for each class during training
4. At prediction time, computes log-probabilities for each class and picks the higher one
5. Outputs accuracy, a confusion matrix plot, and lets you test your own news text

## Results

| Metric | Value |
|---|---|
| Dataset | ~44,000 articles |
| Train / Test split | 80% / 20% |
| Accuracy | ~93% |

![Confusion Matrix](confusion_matrix.png)

## Project Structure

```
python project/
├── fake_news_model.py     # Main model — data loading, training, evaluation
├── confusion_matrix.png   # Output confusion matrix plot
├── requirements.txt       # Python dependencies
└── data/                  # Place Fake.csv and True.csv here (see data/README.md)
```

## Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/fake-news-detection.git
cd fake-news-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download **Fake.csv** and **True.csv** from Kaggle:
👉 https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Place them inside the `data/` folder (see `data/README.md`).

### 4. Run the model
```bash
python fake_news_model.py
```

You'll see accuracy, a confusion matrix, sample predictions, and a prompt to test your own news headline.

## Example Output

```
Simple Fake News Detection Model
-----------------------------------
Total rows:     44898
Training rows:  35918
Testing rows:   8980
Accuracy:       93.21%
Plot saved to:  confusion_matrix.png

Confusion Matrix:
Predicted   FAKE  TRUE
Actual
FAKE        4120   197
TRUE         413  4250

Try your own news text.
Enter title (or press Enter to skip): Biden signs new climate bill
Enter article text: The president signed legislation today...

Prediction: TRUE
```

## Tech Stack

- **Python 3.x**
- **NumPy** — log-probability calculations
- **Pandas** — data loading, word counting, evaluation
- **Matplotlib** — confusion matrix visualization

## License

MIT
