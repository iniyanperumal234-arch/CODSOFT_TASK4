# Spam SMS Detection

A complete baseline ML project using the supplied SMS Spam Collection dataset (5,572 messages), TF-IDF text features and Multinomial Naive Bayes.

## Project contents
- `data/spam.csv`: supplied labeled SMS dataset.
- `train.py`: data cleaning, stratified train/test split, model training, evaluation and model saving.
- `app.py`: Streamlit interface for message predictions.
- `models/`: created automatically when training completes.

## Setup (Windows)
Open a terminal in this folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Dataset format
The included file uses columns `v1` (label: ham/spam) and `v2` (message). The trainer also accepts `label` and `message`.

## Evaluation
The training script prints accuracy, precision, recall, F1-score and a confusion matrix on a held-out 20% test split. Do not treat accuracy alone as proof of production quality.

## Notes
Predictions are estimates. Do not use this simple model as the only security filter for real users.
