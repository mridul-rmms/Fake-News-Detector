import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths — all relative to this file so anyone can run it after downloading
# the dataset from Kaggle into the data/ folder.
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
FAKE_CSV_PATH = BASE_DIR / "data" / "Fake.csv"
TRUE_CSV_PATH = BASE_DIR / "data" / "True.csv"
PLOT_PATH = BASE_DIR / "confusion_matrix.png"


def clean_text(text: str) -> str:
    """Lowercase the text and keep only alphabetic words."""
    text = str(text).lower()
    words = re.findall(r"[a-z]+", text)
    return " ".join(words)


def load_dataset() -> pd.DataFrame:
    """Load Fake.csv and True.csv, label them, and return a combined DataFrame."""
    fake_df = pd.read_csv(FAKE_CSV_PATH)
    true_df = pd.read_csv(TRUE_CSV_PATH)

    fake_df["label"] = "FAKE"
    true_df["label"] = "TRUE"

    fake_df["news_text"] = fake_df["title"].fillna("") + " " + fake_df["text"].fillna("")
    true_df["news_text"] = true_df["title"].fillna("") + " " + true_df["text"].fillna("")

    data = pd.concat(
        [fake_df[["news_text", "label"]], true_df[["news_text", "label"]]],
        ignore_index=True,
    )

    data["news_text"] = data["news_text"].map(clean_text)
    data = data[data["news_text"].str.len() > 0].reset_index(drop=True)
    return data


def split_dataset(data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    shuffled = data.sample(frac=1, random_state=random_state).reset_index(drop=True)
    split_index = int(len(shuffled) * (1 - test_size))
    return shuffled.iloc[:split_index].copy(), shuffled.iloc[split_index:].copy()


class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes classifier with Laplace smoothing built from
    scratch using only numpy and pandas.
    """

    def __init__(self):
        self.fake_word_counts = None
        self.true_word_counts = None
        self.fake_total_words = 0
        self.true_total_words = 0
        self.vocabulary_size = 0
        self.fake_prior = 0.5
        self.true_prior = 0.5

    def fit(self, train_df):
        fake_text = train_df.loc[train_df["label"] == "FAKE", "news_text"]
        true_text = train_df.loc[train_df["label"] == "TRUE", "news_text"]

        fake_words = fake_text.str.split().explode()
        true_words = true_text.str.split().explode()

        self.fake_word_counts = fake_words.value_counts()
        self.true_word_counts = true_words.value_counts()

        self.fake_total_words = int(self.fake_word_counts.sum())
        self.true_total_words = int(self.true_word_counts.sum())
        self.vocabulary_size = len(self.fake_word_counts.index.union(self.true_word_counts.index))

        
        self.fake_prior = len(fake_text) / len(train_df)
        self.true_prior = len(true_text) / len(train_df)

    def predict_one(self, text):
        words = clean_text(text).split()

        fake_score = np.log(self.fake_prior)
        true_score = np.log(self.true_prior)

        for word in words:
            fake_count = self.fake_word_counts.get(word, 0)
            true_count = self.true_word_counts.get(word, 0)

            fake_probability = (fake_count + 1) / (self.fake_total_words + self.vocabulary_size)
            true_probability = (true_count + 1) / (self.true_total_words + self.vocabulary_size)

            fake_score += np.log(fake_probability)
            true_score += np.log(true_probability)

        return "FAKE" if fake_score > true_score else "TRUE"

    def predict(self, text_series):
        return text_series.map(self.predict_one)


def create_confusion_matrix_plot(actual_labels, predicted_labels):
    matrix = pd.crosstab(
        pd.Series(actual_labels, name="Actual"),
        pd.Series(predicted_labels, name="Predicted"),
        dropna=False,
    ).reindex(index=["FAKE", "TRUE"], columns=["FAKE", "TRUE"], fill_value=0)

    plt.figure(figsize=(5, 4))
    plt.imshow(matrix.values, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xticks([0, 1], ["FAKE", "TRUE"])
    plt.yticks([0, 1], ["FAKE", "TRUE"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(col, row, int(matrix.iloc[row, col]), ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()

    return matrix


def show_examples(test_df, predicted_labels, limit=5):
    print("\nSample predictions:")

    preview_df = test_df.copy()
    preview_df["predicted"] = predicted_labels.values

    for _, row in preview_df.head(limit).iterrows():
        short_text = row["news_text"][:100].replace("\n", " ")
        print(f"Predicted: {row['predicted']:4} | Actual: {row['label']:4} | Text: {short_text}...")


def main():
    data = load_dataset()
    train_df, test_df = split_dataset(data, test_size=0.2, random_state=42)


    model = NaiveBayesClassifier()
    model.fit(train_df)


    predicted_labels = model.predict(test_df["news_text"])
    accuracy = (predicted_labels == test_df["label"]).mean()


    matrix = create_confusion_matrix_plot(test_df["label"], predicted_labels)

    print("Simple Fake News Detection Model")
    print("-" * 35)
    print(f"Total rows:     {len(data)}")
    print(f"Training rows:  {len(train_df)}")
    print(f"Testing rows:   {len(test_df)}")
    print(f"Accuracy:       {accuracy:.2%}")
    print(f"Plot saved to:  {PLOT_PATH}")

    print("\nConfusion matrix:")
    print(matrix)

    show_examples(test_df, predicted_labels)

    print("\nTry your own news text.")
    user_title = input("Enter title (or press Enter to skip): ").strip()

    if user_title:
        user_text = input("Enter article text: ").strip()
        combined_text = f"{user_title} {user_text}"
        prediction = model.predict_one(combined_text)
        print(f"\nPrediction: {prediction}")


if __name__ == "__main__":
    main()
