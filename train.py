import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

data = pd.read_csv("messages.csv")
X_train, X_test, y_train, y_test = train_test_split(
    data["message"], data["label"], test_size=0.25, random_state=42, stratify=data["label"]
)
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", MultinomialNB())
])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test), zero_division=0))
while True:
    message = input("Enter an SMS (or type exit): ")
    if message.lower() == "exit":
        break
    print("Prediction:", model.predict([message])[0].upper())
