# Dataset

This folder is intentionally empty in the repository.

The model uses the **Fake and Real News Dataset** from Kaggle.

## Download Instructions

1. Go to: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. Download the dataset (you may need a free Kaggle account)
3. Extract and place **both** files in this `data/` folder:
   - `Fake.csv`
   - `True.csv`

Your folder should look like:
```
data/
├── Fake.csv
├── True.csv
└── README.md   ← this file
```

Then run:
```bash
python fake_news_model.py
```
