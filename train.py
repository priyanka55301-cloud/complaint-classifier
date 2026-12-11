import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from nlp import preprocess

df = pd.read_csv("data.csv")
df["clean"] = df["text"].apply(preprocess)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["category"], test_size=0.25, random_state=42, stratify=df["category"])

model = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10))
model.fit(X_train, y_train)
print("Accuracy:", model.score(X_test, y_test))

joblib.dump(model, "model.pkl")
print("Model save ho gaya")