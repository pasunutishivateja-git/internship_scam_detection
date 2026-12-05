# internship_scam_detection

Internship Scam Detection System

A desktop machine learning application built with Python and Tkinter to detect fraudulent internship postings (is_fake_posting / is_fake_score). The application combines natural language processing, pretrained transformer embeddings, class-imbalance handling, and multiple supervised classification models to evaluate internship descriptions and flag potential scams.

Features

User & Admin Authentication: Session-persistent login and signup system (SESSION_FILE) with separate user and admin views.

Interactive Desktop GUI: Multi-screen Tkinter interface supporting dataset loading, preprocessing, feature extraction, model evaluation, and real-time posting verification.

NLP & Feature Engineering:

Text cleaning and lemmatization via NLTK (WordNetLemmatizer).

Dense semantic feature extraction using pretrained transformer embeddings (Helsinki-NLP/opus-mt-en-fr / MarianMT).

Class imbalance mitigation using SMOTE (Synthetic Minority Over-sampling Technique).

Multi-Classifier Benchmarking: Trains and evaluates multiple scikit-learn classifiers—including K-Nearest Neighbors (KNN), Linear Discriminant Analysis (LDA), Multi-Layer Perceptron (MLP), and SLIMClassifier—with automated metric tracking (MetricsCalculator).

Fast Model Persistence: Caches extracted features and trained models as .pkl files with conditional checks to bypass slow recomputation on subsequent runs.

Tech Stack

Language: Python 3.x

GUI Framework: Tkinter

NLP & Embeddings: NLTK, Hugging Face transformers (Helsinki-NLP/opus-mt-en-fr), PyTorch

Machine Learning & Data: scikit-learn, imbalanced-learn (SMOTE), pandas, numpy, joblib / pickle

Project Structure

internship_scam_detection/
├── main.py                 # Entry point: Tkinter GUI, session auth, and ML workflow orchestration
├── dataset/                # Training and testing internship posting datasets
├── models/                 # Saved .pkl feature dictionaries and trained classifier artifacts
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation



Installation & Setup

Clone the repository:

git clone https://github.com/pasunutishivateja-git/internship_scam_detection.git
cd internship_scam_detection



Create and activate a virtual environment (recommended):

python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate





Install dependencies:

pip install pandas numpy scikit-learn imbalanced-learn nltk transformers torch



Download required NLTK corpora (first run only):

import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')



Usage

Launch the application:

python main.py



Sign Up / Log In: Create a user account or log in via the home screen.

Run the ML Pipeline (Admin / Setup Workflow):

Step 1: Upload the internship postings CSV dataset.

Step 2: Preprocess text and extract embeddings (automatically saved as .pkl for faster reloads).

Step 3: Train classifiers and compare accuracy, precision, recall, and F1-scores.

Predict: Enter or upload an internship posting description to compute its legitimacy status and is_fake_score.
