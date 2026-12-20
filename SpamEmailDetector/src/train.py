
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Definir les chemins
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "spam.csv"
MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# 2. Charger le dataset
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# 3. Nettoyer les donnees
df = df.dropna()
df = df.drop_duplicates()

# Garder uniquement ham et spam
df = df[df["label"].isin(["ham", "spam"])]

print("Nombre de messages :", len(df))
print("\nRepartition :")
print(df["label"].value_counts())

# 4. Definir X et y
X = df["message"]
y = df["label"]

# 5. Diviser les donnees
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining :", len(X_train))
print("Testing :", len(X_test))

# 6. Creer le pipeline ML
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        MultinomialNB()
    )
])

# 7. Entrainer le modele
print("\nEntrainement en cours...")
model.fit(X_train, y_train)

# 8. Faire des predictions
y_pred = model.predict(X_test)

# 9. Evaluer le modele
accuracy = accuracy_score(y_test, y_pred)

print("\n===== RESULTATS =====")
print("Accuracy :", round(accuracy * 100, 2), "%")

print("\nClassification Report :")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix :")
print(confusion_matrix(y_test, y_pred))

# 10. Sauvegarder le modele complet
model_path = MODEL_DIR / "spam_pipeline.pkl"

joblib.dump(model, model_path)

print("\nModele sauvegarde avec succes !")
print("Emplacement :", model_path)
