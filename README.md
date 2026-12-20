
# 📧 Spam Email Detector

## 📌 About the Project

Spam Email Detector is a beginner-friendly Machine Learning project that classifies text messages into two categories:

- Spam: Unwanted or suspicious messages.
- Ham: Normal and legitimate messages.

The application uses Python, Scikit-learn and Streamlit.

## 🎯 Project Objectives

- Learn the fundamentals of Machine Learning.
- Understand text preprocessing and NLP.
- Apply TF-IDF vectorization.
- Train a Naive Bayes classifier.
- Evaluate a classification model.
- Build an interactive web application.

## 🛠️ Technologies

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- Streamlit
- Joblib

## 📂 Project Structure

```text
SpamEmailDetector/
├── data/
├── models/
├── src/
│   ├── train.py
│   └── predict.py
├── app/
│   └── streamlit_app.py
├── notebooks/
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/sihamelkhadir/SpamEmailDetector.git
```

Enter the project directory:

```bash
cd SpamEmailDetector
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🚀 Usage

First, download the SMS Spam Collection dataset from UCI and place it in the data directory as spam.csv.

Train the model:

```bash
python src/train.py
```

Run the application:

```bash
python -m streamlit run app/streamlit_app.py
```

## 🧠 Machine Learning Approach

- Dataset: SMS Spam Collection
- Feature Extraction: TF-IDF
- Classification Algorithm: Multinomial Naive Bayes
- Evaluation: Accuracy, Precision, Recall and F1-score

## 👩‍💻 Author

Siham El Khadir

Master Artificial Intelligence – ENSIAS

GitHub: https://github.com/sihamelkhadir
