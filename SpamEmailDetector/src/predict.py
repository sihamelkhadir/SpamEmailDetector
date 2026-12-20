
import joblib
from pathlib import Path
# Chemin du modele
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "spam_pipeline.pkl"
# Charger le modele
model = joblib.load(MODEL_PATH)
def predict_message(message):
    if not message or not message.strip():
        raise ValueError("Le message ne peut pas etre vide.")
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    confidence = max(probabilities) * 100
    return prediction, confidence


# Test
if __name__ == "__main__":

    message = input("Entrez votre message : ")

    prediction, confidence = predict_message(message)

    print("\n===== RESULTAT =====")

    if prediction == "spam":
        print("Attention ! Ce message est un SPAM.")
    else:
        print("Ce message semble normal (HAM).")

    print("Confiance du modele :", round(confidence, 2), "%")
