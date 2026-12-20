
import sys
from pathlib import Path
import streamlit as st
# Ajouter la racine du projet au chemin Python
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from src.predict import predict_message
# Configuration de la page
st.set_page_config( page_title="Spam Email Detector", page_icon="📧",layout="centered")
# Style CSS
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
.title {
    text-align: center;
    color: #1e3a8a;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #64748b;
}
</style>
""", unsafe_allow_html=True)

# Titre
st.markdown(
    '<div class="title">📧 Spam Email Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered message classification</div>',
    unsafe_allow_html=True
)

st.divider()

# Introduction
st.write(
    "Enter your email or message below. "
    "Our Machine Learning model will analyze it."
)

# Zone de texte
message = st.text_area(
    "Your message",
    placeholder="Example: Congratulations! You won a free prize...",
    height=180
)

# Bouton de prediction
if st.button("🔍 Analyze Message", use_container_width=True):

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        try:
            prediction, confidence = predict_message(message)

            st.divider()

            if prediction == "spam":

                st.error("🚨 SPAM DETECTED!")

                st.write(
                    "This message has been classified as spam."
                )

            else:

                st.success("✅ NOT SPAM")

                st.write(
                    "This message appears to be a normal message."
                )

            st.metric(
                "Model confidence",
                f"{confidence:.2f}%"
            )

        except Exception as e:

            st.error(f"An error occurred: {e}")

st.divider()

st.caption(
    "Spam Email Detector | Beginner Machine Learning Project"
)
