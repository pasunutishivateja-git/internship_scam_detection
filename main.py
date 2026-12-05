from tkinter import *
import tkinter
import tkinter as tk
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog
from tkinter import messagebox
import json
import time
import random
import hashlib
import smtplib
from email.mime.text import MIMEText
import lmdb
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ===============================
# Core Python Libraries
# ===============================
import os
import pickle
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from scipy.special import expit  # sigmoid

# ===============================
# Data Visualization
# ===============================
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from PIL import Image, ImageTk
import cv2
# ===============================
# System & Utilities
# ===============================
import os
import joblib
import numpy as np
from tqdm import tqdm
import re

# ===============================
# NLP: NLTK 
# ===============================
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.util import ngrams

# ===============================
# Scikit-learn: Preprocessing, Models, Metrics
# ===============================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import joblib, os
from sklearn.linear_model import SGDClassifier, PassiveAggressiveClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from imodels import GreedyTreeClassifier
from sklearn.model_selection import train_test_split

#import tensorflow as tf
#from tensorflow.keras.models import Sequential, Model, load_model
#from tensorflow.keras.layers import Dense, Input, Embedding, Conv1D, GlobalMaxPooling1D, LSTM, Dropout
#from tensorflow.keras.preprocessing.text import Tokenizer
#from tensorflow.keras.preprocessing.sequence import pad_sequences
#from tensorflow.keras.utils import to_categorical

import torch
from metrics_calculator import MetricsCalculator
from graphs import GraphPlotter
from transformers import (
    AutoTokenizer, AutoModel,
    RobertaTokenizer, RobertaModel,
    BertTokenizer, BertForSequenceClassification,
    XLNetTokenizer, XLNetForSequenceClassification
)
import os
import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm
from transformers import MarianTokenizer, MarianMTModel
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from slim_classifier import SLIMClassifier

import os
import joblib

from sklearn.model_selection import train_test_split


nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
from tqdm import tqdm
tqdm.pandas()

MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

target_cols = ["is_fake_posting"]
dataset = None
X = None
Y_dict = None
features_dict = None
labels_dict = None
metrics_calculator_dict = {}

def uploadDataset(): 
    global dataset
    filename = filedialog.askopenfilename(initialdir = "Dataset")
    text.delete('1.0', END)
    text.insert(END,filename+' Loaded\n')
    dataset = pd.read_csv(filename)
    text.insert(END,str(dataset.head())+"\n\n")

def preprocess_data(df, save_path=None, target_cols=None):

    global label_encoders
    label_encoders = {}  # dictionary to hold encoders for each target column

    if save_path and os.path.exists(save_path):
        print(f"Loading existing preprocessed file: {save_path}")
        df = pd.read_csv(save_path)
    else:
        print("Preprocessing data" + (f" and saving to: {save_path}" if save_path else " (no saving)"))
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))

        def clean_text(text):
            text = str(text).lower()
            tokens = word_tokenize(text)
            tokens = [lemmatizer.lemmatize(t) for t in tokens if t.isalnum() and t not in stop_words]
            return ' '.join(tokens)

        # Separate target columns
        target_df = None
        if target_cols:
            existing_targets = [col for col in target_cols if col in df.columns]
            target_df = df[existing_targets].copy()
            df = df.drop(columns=existing_targets)

        text_columns = df.select_dtypes(include='object').columns
        for col in tqdm(text_columns,
                        desc="Processing Text Columns",
                        unit="column"):
            
            df[f'processed_{col}'] = df[col].progress_apply(clean_text)
            
        # Drop original text columns
        df.drop(columns=text_columns, inplace=True)

        # Reattach target columns
        if target_df is not None:
            for col in target_df.columns:
                df[col] = target_df[col]

        # Save only if path is specified
        if save_path:
            df.to_csv(save_path, index=False)

    # Select processed and numerical columns
    processed_text_cols = [col for col in df.columns if col.startswith('processed_')]
    non_text_cols = [col for col in df.columns if col not in processed_text_cols + (target_cols if target_cols else [])]

    # Join processed text columns into one string
    X_text = df[processed_text_cols].astype(str).agg(' '.join, axis=1)

    # Combine with numerical columns if any
    X_numeric = df[non_text_cols].values if non_text_cols else None
    if X_numeric is not None and len(X_numeric) > 0:
        X = [f"{text} {' '.join(map(str, numeric))}" for text, numeric in zip(X_text, X_numeric)]
    else:
        X = X_text.tolist()

    # Encode multiple target columns
    Y_dict = {}
    if target_cols:
        for col in target_cols:
            if col in df.columns:
                le = LabelEncoder()
                Y_dict[col] = le.fit_transform(df[col])
                label_encoders[col] = le

    return X, Y_dict

def plot_target_distributions(Y_dict):

    # Convert to DataFrame
    y_df = pd.DataFrame(Y_dict)

    # Loop through each target column
    for col in y_df.columns:

        # Print total number of rows
        total_rows = len(y_df[col])
        print(f"{col} → Total Rows: {total_rows}")

        # Plot count distribution
        plt.figure(figsize=(6, 4))
        ax = sns.countplot(x=y_df[col])

        # Add count labels on each bar
        for p in ax.patches:
            height = p.get_height()
            ax.annotate(
                f'{height}',                     # text
                (p.get_x() + p.get_width()/2, height),  # position
                ha='center', va='bottom', 
                fontsize=10, fontweight='bold'
            )

        plt.title(f'Class Distribution: {col}')
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.show()


def Preprocess_Dataset_button():
    global dataset, X, Y_dict
    global metrics_calculator_dict, target_cols

    X, Y_dict = preprocess_data(
        dataset,
        save_path=f"{MODEL_DIR}/cleaned_data.csv",
        target_cols=target_cols
    )

    metrics_calculator_dict = {}

    print("Extracted Label Classes:\n")

    for col, le in label_encoders.items():

        labels = list(le.classes_)  # class names list

        # Print readable summary
        print(f"Target: {col}")
        for idx, class_name in enumerate(labels):
            print(f"  {idx}: {class_name}")
        print()

        # Save labels
        label_file = os.path.join(MODEL_DIR, f"labels_{col}.npy")
        np.save(label_file, np.array(labels), allow_pickle=True)

        # Create metrics calculator
        metrics_calculator_dict[col] = MetricsCalculator(
            labels,
            text_widget=text
        )
    text.insert(END, "\n--- Preprocessing Completed ---\n")
    text.insert(END, f"Total Processed Records: {len(X)}\n")
    text.insert(END, f"Sample Cleaned Text: {X[0][:100]}...\n")
    text.insert(END, f"Target Classes: {list(label_encoders[target_cols[0]].classes_)}\n\n")
    text.see(END)

    print("Labels saved successfully!\n")
    

def eda_nlp_analysis():
    X_text = X
    num_words=100
    top_n_words=20
    
    print("Generating NLP EDA Visualizations..."+"\n\n")

    all_tokens = [word for doc in X_text for word in word_tokenize(doc)]

    word_freq = Counter(all_tokens)
    wc = WordCloud(width=800, height=400, max_words=num_words, background_color='white').generate_from_frequencies(word_freq)

    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(f"Top {num_words} Words - WordCloud")
    plt.show()

    common_words = word_freq.most_common(top_n_words)
    words, counts = zip(*common_words)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=list(counts), y=list(words), palette="viridis")
    plt.title(f"Top {top_n_words} Most Frequent Words")
    plt.xlabel("Count")
    plt.ylabel("Word")
    plt.show()

    doc_lengths = [len(word_tokenize(doc)) for doc in X_text]
    plt.figure(figsize=(10, 5))
    sns.histplot(doc_lengths, bins=20, kde=True, color='teal')
    plt.title("Distribution of Document Lengths (in words)")
    plt.xlabel("Number of Words per Document")
    plt.ylabel("Frequency")
    plt.show()

    all_pos = [tag for _, tag in pos_tag(all_tokens)]
    pos_counts = Counter(all_pos).most_common()
    pos_tags, pos_freqs = zip(*pos_counts)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=list(pos_tags), y=list(pos_freqs), palette="coolwarm")
    plt.title("Part of Speech (POS) Tag Frequency")
    plt.xlabel("POS Tag")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45)
    plt.show()

    bigrams = list(ngrams(all_tokens, 2))
    bigram_freq = Counter(bigrams).most_common(top_n_words)
    bigram_labels = [' '.join(b) for b, _ in bigram_freq]
    bigram_counts = [count for _, count in bigram_freq]

    plt.figure(figsize=(10, 5))
    sns.barplot(x=bigram_counts, y=bigram_labels, palette="magma")
    plt.title(f"Top {top_n_words} Bigrams")
    plt.xlabel("Count")
    plt.ylabel("Bigram")
    plt.show()

import warnings
warnings.filterwarnings("ignore")
#eda_nlp_analysis() 


def MMT_feature_extraction(
        texts,
        model_name,
        batch_size=8,
        pooling='mean',
        device=None):

    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)

    model.eval()

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model.to(device)

    all_embs = []

    for i in tqdm(
        range(0, len(texts), batch_size),
        desc="Extracting Marian MMT embeddings"
    ):

        batch = texts[i:i + batch_size]

        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )

        enc = {
            k: v.to(device)
            for k, v in enc.items()
        }

        with torch.no_grad():

            encoder_outputs = model.get_encoder()(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"]
            )

        hidden_states = encoder_outputs.last_hidden_state

        if pooling == 'mean':

            mask = enc["attention_mask"].unsqueeze(-1).float()

            sum_embeddings = torch.sum(
                hidden_states * mask,
                dim=1
            )

            sum_mask = torch.clamp(
                mask.sum(dim=1),
                min=1e-9
            )

            embs = sum_embeddings / sum_mask

        elif pooling == 'cls':

            embs = hidden_states[:, 0, :]

        else:

            raise ValueError(
                "pooling must be 'cls' or 'mean'"
            )

        all_embs.append(
            embs.cpu().numpy()
        )

    X = np.vstack(all_embs)

    return X, model

def feature_extraction(
        X_text,
        method='MMT_Embeddings',
        model_dir='model',
        is_train=True):

    x_file = os.path.join(
        model_dir,
        f'X_{method}.pkl'
    )

    print(
        f"[INFO] Feature extraction method: {method}, "
        f"Train mode: {is_train}\n\n"
    )

    model_name = 'Helsinki-NLP/opus-mt-en-fr'

    if is_train:

        if os.path.exists(x_file):

            print(
                f"[INFO] Loading cached MMT embeddings "
                f"from {x_file}\n\n"
            )

            X = joblib.load(x_file)

        else:

            print(
                "[INFO] Computing Marian MMT embeddings...\n\n"
            )

            X, model = MMT_feature_extraction(
                X_text,
                model_name=model_name,
                pooling='mean'
            )

            os.makedirs(
                model_dir,
                exist_ok=True
            )

            joblib.dump(
                X,
                x_file
            )

    else:

        print(
            "[INFO] Performing MMT embedding extraction "
            "for testing...\n\n"
        )

        X, model = MMT_feature_extraction(
            X_text,
            model_name=model_name,
            pooling='mean'
        )

    return X

def feature_extraction_button():

    global X, features
    global features_dict, labels_dict, target_cols

    from imblearn.over_sampling import SMOTE, RandomOverSampler

    # ---------------- FEATURE EXTRACTION ----------------
    text.insert(END, "Loading/Extracting features, please wait...\n")
    main.update()  # <-- Add this 1 line

    features = feature_extraction(
        X,
        method='MMT_Embeddings',
        model_dir=MODEL_DIR,
        is_train=True
    )

    original_features = {}
    original_labels = {}

    for i, (key, y) in enumerate(
        Y_dict.items(),
        start=1
    ):

        print(
            f"\n🔹 Processing '{key}' (Original)...\n"
        )

        original_features[
            f'features{i}'
        ] = features

        original_labels[
            f'Y{i}'
        ] = y

        print(
            f"Dataset: features{i}.shape = {features.shape}, "
            f"Y{i}.shape = {y.shape}\n"
        )

    # ---------------- BALANCING ----------------

    resampled_features = {}
    resampled_labels = {}

    target_names = target_cols

    for idx, name in enumerate(
        target_names,
        start=1
    ):

        X_target = original_features[
            f'features{idx}'
        ]

        y_target = original_labels[
            f'Y{idx}'
        ]

        # -------- Before Sampling --------

        classes_before, counts_before = np.unique(
            y_target,
            return_counts=True
        )

        min_class_count = np.min(
            counts_before
        )

        try:

            # Use RandomOverSampler when
            # any class has fewer than 6 samples

            if min_class_count < 6:

                sampler = RandomOverSampler(
                    random_state=42
                )

                sampler_name = "RandomOverSampler"

            else:

                sampler = SMOTE(
                    random_state=42
                )

                sampler_name = "SMOTE"

            X_res, y_res = sampler.fit_resample(
                X_target,
                y_target
            )

        except Exception as e:

            print(
                f"Sampling Failed for {name}: {str(e)}\n"
                f"Original data retained.\n"
            )

            X_res = X_target
            y_res = y_target

            sampler_name = "None"

        # -------- After Sampling --------

        classes_after, counts_after = np.unique(
            y_res,
            return_counts=True
        )

        resampled_features[
            name
        ] = X_res

        resampled_labels[
            name
        ] = y_res

        print(
            f"{sampler_name} Applied for {name}:"
        )

        print(
            f"Before: "
            f"{dict(zip(classes_before, counts_before))}"
        )

        print(
            f"After : "
            f"{dict(zip(classes_after, counts_after))}"
        )

        print(
            f"New shape: "
            f"{X_res.shape}, {y_res.shape}\n"
        )

        # -------- Bar Graph --------

        plt.figure(figsize=(8, 5))
        x_before = np.arange(
            len(classes_before)
        )

        x_after = np.arange(
            len(classes_after)
        )

        plt.bar(
            x_before - 0.2,
            counts_before,
            width=0.4,
            label="Before Sampling"
        )

        plt.bar(
            x_after + 0.2,
            counts_after,
            width=0.4,
            label="After Sampling"
        )

        plt.xticks(
            x_before,
            classes_before
        )

        plt.xlabel(
            "Class Labels"
        )

        plt.ylabel(
            "Number of Samples"
        )

        plt.title(
            f"{name}: Before vs After {sampler_name}"
        )

        plt.legend()

        plt.tight_layout()

        plt.show()

    # ---------------- SAVE RESULTS ----------------


    features_dict = resampled_features
    labels_dict = resampled_labels
    print(
        "\nFeature Extraction + Class Balancing "
        "Completed Successfully\n"
    )

    # ---------------- SUMMARY ----------------

    print(
        "Balanced Dataset Summary:\n"
    )

    for key in labels_dict:

        classes, counts = np.unique(
            labels_dict[key],
            return_counts=True
        )

        print(
            f"{key}: "
            f"{dict(zip(classes, counts))}"
        )
    text.insert(END, "\n--- Feature Extraction & Balancing Completed ---\n")
    text.insert(END, f"MarianMT Embedding Shape: {features.shape}\n")
    for key in labels_dict:
        classes, counts = np.unique(labels_dict[key], return_counts=True)
        text.insert(END, f"Balanced '{key}': {dict(zip(classes, counts))}\n")
    text.insert(END, "\n")
    text.see(END)


def train_ml_models(
    Algorithm_prefix,
    features_dict,
    Y_dict,
    algorithm
):

    ml_models = {}

    model_mapping = {

        # Existing Models
        "KNN": KNeighborsClassifier,
        "LDA": LinearDiscriminantAnalysis,
        "MLP": MLPClassifier,

        # Proposed Model
        # SLIM internally uses Random Forest
        "Proposed": SLIMClassifier
    }

    if algorithm not in model_mapping:

        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )
    text.insert(END, f"Running {algorithm}, please wait...\n")
    main.update()  # <-- Add this 1 line
    for target_name, y_encoded in Y_dict.items():

        X = features_dict[target_name]

        model_cls = model_mapping[algorithm]

        model_path = (
            f"{MODEL_DIR}/"
            f"Transformer_Embeddings_"
            f"{target_name}_"
            f"{algorithm}_model.pkl"
        )

        algo_name = (
            f"{Algorithm_prefix} "
            f"{algorithm} "
            f"[{target_name}]"
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=0.2,
            random_state=42,
            stratify=y_encoded
        )

        if algorithm == "KNN":

            mdl = model_cls(
                n_neighbors=5,
                weights="distance",
                metric="minkowski"
            )

        elif algorithm == "LDA":

            mdl = model_cls(
                solver="svd"
            )

        elif algorithm == "MLP":

            mdl = model_cls(
                hidden_layer_sizes=(100,),
                activation="relu",
                solver="adam",
                max_iter=200,
                random_state=42
            )

        elif algorithm == "Proposed":

            mdl = model_cls(
                alpha=0.001,
                max_iter=1000,
                n_estimators=100,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=42
            )

        train_model = False
        
        if os.path.exists(model_path):

            print(
                f"[LOAD] Existing "
                f"{algorithm} model for: "
                f"{target_name}"
            )
            try:
                mdl = joblib.load(
                     model_path
                )
            except(EOFError,FileNotFoundError):
                print("[WARNING] Corrupted model found. Retraining...")
                if os.path.exists(model_path):
                    os.remove(model_path)
                train_model = True
        else:

            print(
                f"[TRAIN] {algorithm} model "
                f"→ Target: {target_name}"
            )
            
            train_model = True

        if train_model:
            mdl.fit(
                X_train,
                y_train
            )

            joblib.dump(
                mdl,
                model_path,
                compress=("lzma", 3)
            )

            print(
                f"[SAVE] Model saved: "
                f"{model_path}"
            )

        y_pred = mdl.predict(
            X_test
        )

        try:

            y_score = mdl.predict_proba(
                X_test
            )

        except Exception as e:

            print(
                f"[INFO] predict_proba unavailable "
                f"for {algorithm}: {e}"
            )

            y_score = None

        if target_name in metrics_calculator_dict:

            metrics_calculator_dict[
                target_name
            ].calculate_metrics(
                algo_name,
                y_pred,
                y_test,
                y_score
            )

        ml_models[
            f"{target_name}_{algorithm}"
        ] = mdl
    return ml_models


def existing_classifier1_button():
    global features_dict, labels_dict
    if features_dict is None or labels_dict is None:
        messagebox.showwarning("Step Missing", "Please run Upload Dataset, Preprocessing, and Feature Extraction first.")
        return

    text.delete('1.0', END)
    models = train_ml_models(
        "MMT_Embeddings",
        features_dict,
        labels_dict,
        "KNN"
    )


def existing_classifier2_button():
    text.delete('1.0', END)
    global features_dict, labels_dict

    models = train_ml_models(
        "MMT_Embeddings",
        features_dict,
        labels_dict,
        "LDA"
    )


def existing_classifier3_button():
    text.delete('1.0', END)
    global features_dict, labels_dict

    models = train_ml_models(
        "MMT_Embeddings",
        features_dict,
        labels_dict,
        "MLP"
    )


def proposed_classifier_button():
    text.delete('1.0', END)
    global features_dict, labels_dict

    models = train_ml_models(
        "MMT_Embeddings",
        features_dict,
        labels_dict,
        "Proposed"
    )


def prediction_button():

    import re
    import joblib
    import numpy as np
    import pandas as pd
    from pathlib import Path

    global df_result

    # ---------------- LOAD TEST DATA ----------------
    test_filename = r"Test.csv"

    df_test1 = pd.read_csv(test_filename)
    df_result = df_test1.copy()

    print(f"\nLoaded Test File: {test_filename}")
    print(f"Total Test Samples: {len(df_test1)}")

    # ---------------- PREPROCESS ----------------
    print("\nPreprocessing test data...")
    df_test, _ = preprocess_data(df_test1)

    # ---------------- FEATURE EXTRACTION ----------------
    print("\nExtracting Transformer embeddings...")

    base_features_test = feature_extraction(
        df_test,
        method='Transformer_Embeddings',
        is_train=False
    )

    # ---------------- MODEL DIRECTORY ----------------
    model_dir = Path(MODEL_DIR)

    if not model_dir.exists():
        print(f"\nModel directory not found: {model_dir}")
        return

    # ---------------- FIND MODELS ----------------
    model_files = list(
        model_dir.glob(
            "Transformer_Embeddings_*_Proposed_model.pkl"
        )
    )

    if len(model_files) == 0:
        print("\nNo proposed models found.")
        return

    print(f"\nFound {len(model_files)} proposed models")

    # ---------------- PREDICTION ----------------
    for model_file in model_files:

        match = re.search(
            r"Transformer_Embeddings_(.*?)_Proposed_model\.pkl",
            model_file.name
        )

        if not match:
            continue

        target_name = match.group(1).strip()

        print("\n" + "=" * 60)
        print(f"Loading Proposed Model : {target_name}")
        print("=" * 60)

        label_file = model_dir / f"labels_{target_name}.npy"

        if not label_file.exists():
            print(f"Labels file not found: {label_file}")
            continue

        try:
            labels = np.load(
                label_file,
                allow_pickle=True
            )

            model = joblib.load(model_file)

            y_pred = model.predict(base_features_test)

            mapped = [labels[int(i)] for i in y_pred]

            pred_col = f"Predicted_{target_name}"

            df_result[pred_col] = mapped

            print(f"Prediction completed for {target_name}")

        except Exception as e:
            print(f"Error in {target_name}: {str(e)}")

    # ---------------- DISPLAY RESULTS ----------------
    pred_cols = [
        c for c in df_result.columns
        if c.startswith("Predicted_")
    ]
    text.delete('1.0', END)
    text.insert(END, "=" * 60 + "\n")
    text.insert(END, "PREDICTION RESULTS\n")
    text.insert(END, "=" * 60 + "\n")

    for i, row in df_result.iterrows():
        text.insert(END, f"\nRow {i + 1}\n" + "-" * 40 + "\n")
        for col in df_result.columns:
            if col not in pred_cols:
                text.insert(END, f"{col}: {row[col]}\n")
        text.insert(END, "\nPredictions:\n")
        for col in pred_cols:
            text.insert(END, f"{col}: {row[col]}\n")

    text.insert(END, "\nPrediction completed successfully.\n")
    
    return df_result

   
def graph_button():
    text.delete('1.0', END)
    for target_name, calculator in metrics_calculator_dict.items():
        if calculator.metrics_df.empty:
            text.insert(END, f"No metrics found for {target_name}\n")
            continue

        df_h = calculator.metrics_df[['Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].copy()
        df_h = df_h.round(3)

        first_alg = df_h['Algorithm'].iloc[0]
        detected_name = re.search(r'\[(.*?)\]', first_alg)
        extracted_target = detected_name.group(1) if detected_name else target_name

        df_h['Algorithm'] = df_h['Algorithm'].str.replace(r'\s*\[.*?\]', '', regex=True)

        text.insert(END, f"\n=== Performance Comparison for {extracted_target} ===\n\n")
        text.insert(END, df_h.to_string(index=False) + "\n\n")

        # Plot bar graph
        df_plot = df_h.set_index('Algorithm')
        df_plot.plot(kind='bar', figsize=(10, 6))
        plt.title(f"Classifier Performance Comparison ({extracted_target})")
        plt.ylabel("Score")
        plt.xticks(rotation=15)
        plt.ylim(0, 105)
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.show()


def close_button():
    main.destroy()


# ============================================================
# EMAIL & LMDB AUTHENTICATION CONFIGURATION
# ============================================================
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
EMAIL_ADDRESS = "shivatejapasunuti@gmail.com"
EMAIL_PASSWORD = "jegc qxhc dtbs bnqp"

LMDB_PATH = "internship_users_lmdb"
env = lmdb.open(LMDB_PATH, map_size=10 * 1024 * 1024)

generated_otp = ""
otp_time = 0
forgot_username = ""
pending_signup = {}
MAX_OTP_TIME = 300  # 5 minutes

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def send_otp_email(to_email, otp):
    subject = "Email Verification OTP - Internship Scam Detection"
    body = f"Hello,\n\nYour One Time Password (OTP) is:\n\n{otp}\n\nThis OTP is valid for 5 minutes.\n\nThank You."
    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = EMAIL_ADDRESS
    msg["To"] = to_email
    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
    except Exception as e:
        messagebox.showerror("Email Error", str(e))

def user_exists(username):
    with env.begin() as txn:
        return txn.get(username.encode()) is not None

def user_get(username):
    with env.begin() as txn:
        data = txn.get(username.encode())
        if data:
            try:
                user_record = json.loads(data.decode())
                if not isinstance(user_record, dict):
                    return None
                user_record.setdefault("username", username)
                user_record.setdefault("password", "")
                user_record.setdefault("role", "User")
                user_record.setdefault("email", "")
                user_record.setdefault("phone", "")
                return user_record
            except Exception:
                return None
    return None

def user_add(username, password_hash, role, email, phone):
    user_record = {"username": username, "password": password_hash, "role": role, "email": email, "phone": phone}
    with env.begin(write=True) as txn:
        txn.put(username.encode(), json.dumps(user_record).encode())

def user_update_password(username, new_password_hash):
    with env.begin(write=True) as txn:
        data = txn.get(username.encode())
        if data is None:
            return False
        user = json.loads(data.decode())
        user["password"] = new_password_hash
        txn.put(username.encode(), json.dumps(user).encode())
    return True

def generate_otp():
    global generated_otp, otp_time
    generated_otp = str(random.randint(100000, 999999))
    print(f"Generated OTP: {generated_otp}")
    otp_time = time.time()
    return generated_otp

def otp_expired():
    return (time.time() - otp_time) > MAX_OTP_TIME

def clear_otp():
    global generated_otp, otp_time
    generated_otp = ""
    otp_time = 0

SESSION_FILE = "admin_session.json"

def save_admin_session(username):
    with open(SESSION_FILE, "w") as f:
        json.dump({"username": username, "role": "Admin"}, f)

def load_admin_session():
    if os.path.exists(SESSION_FILE):
        try:
            with open(SESSION_FILE, "r") as f:
                data = json.load(f)
            user = user_get(data.get("username", ""))
            if user and user.get("role") == "Admin":
                return user
        except Exception:
            pass
    return None

def clear_admin_session():
    if os.path.exists(SESSION_FILE):
        try:
            os.remove(SESSION_FILE)
        except Exception:
            pass

# ============================================================
# MODERN UI THEME & HELPERS
# ============================================================
UI_BG = "#A2D6ED"
UI_CARD = "#FFFFFF"
UI_WHITE = "#FFFFFF"
UI_NAVY = "#1F3A52"
UI_TEXT = "#2D4A5E"
UI_MUTED = "#7A9CAE"
UI_BORDER = "#D6E4ED"
UI_BLUE = "#00A8E8"
UI_BLUE_DARK = "#0077B6"
UI_CYAN = "#00C4D6"
UI_SUCCESS = "#4ECA9A"

current_role = None
content_frame = None
header_frame = None
popup_window = None

def _clear_frame(frame):
    if frame is None:
        return
    for child in frame.winfo_children():
        try:
            child.destroy()
        except Exception:
            pass

def _modern_button(parent, text_value, command, width=22, primary=False, bg_color=None, fg_color=None):
    if bg_color:
        bg = bg_color
        fg = fg_color if fg_color else UI_NAVY
        active = "#DCE8F0"
    else:
        bg = UI_BLUE if primary else UI_WHITE
        fg = UI_WHITE if primary else UI_NAVY
        active = UI_BLUE_DARK if primary else "#EAF2FB"

    return tk.Button(
        parent,
        text=text_value,
        command=command,
        font=("Segoe UI", 10, "bold"),
        width=width,
        height=2,
        bg=bg,
        fg=fg,
        activebackground=active,
        activeforeground=fg if bg_color else (UI_WHITE if primary else UI_NAVY),
        relief="flat",
        bd=0,
        cursor="hand2",
        padx=10
    )

def _card(parent, title, value, subtitle="", accent=UI_BLUE):
    card = tk.Frame(parent, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, bd=0)
    tk.Frame(card, bg=accent, width=5).pack(side="left", fill="y")
    body = tk.Frame(card, bg=UI_CARD)
    body.pack(side="left", fill="both", expand=True, padx=16, pady=12)

    tk.Label(body, text=title, bg=UI_CARD, fg=UI_MUTED, font=("Segoe UI", 9, "bold"), anchor="w").pack(anchor="w")
    tk.Label(body, text=value, bg=UI_CARD, fg=UI_TEXT, font=("Segoe UI", 17, "bold"), anchor="w").pack(anchor="w", pady=(3, 0))
    if subtitle:
        tk.Label(body, text=subtitle, bg=UI_CARD, fg=UI_MUTED, font=("Segoe UI", 8), anchor="w").pack(anchor="w", pady=(2, 0))
    return card

def _center_window(win, width, height):
    main.update_idletasks()
    x = main.winfo_rootx() + max(0, (main.winfo_width() - width) // 2)
    y = main.winfo_rooty() + max(0, (main.winfo_height() - height) // 2)
    win.geometry(f"{width}x{height}+{x}+{y}")

def create_popup(title, width, height):
    global popup_window
    if popup_window is not None:
        try:
            popup_window.destroy()
        except Exception:
            pass
    popup_window = tk.Toplevel(main)
    popup_window.title(title)
    popup_window.configure(bg=UI_BG)
    popup_window.resizable(False, False)
    popup_window.transient(main)
    popup_window.grab_set()
    popup_window.lift()
    popup_window.focus_force()
    _center_window(popup_window, width, height)
    return popup_window

def _modern_entry(parent, label_text, show=None):
    wrapper = tk.Frame(parent, bg=UI_WHITE)
    wrapper.pack(fill="x", padx=34, pady=7)
    tk.Label(wrapper, text=label_text, bg=UI_WHITE, fg=UI_TEXT, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 4))
    entry = tk.Entry(
        wrapper,
        show=show if show else "",
        font=("Segoe UI", 11),
        bg="#F8FAFC",
        fg=UI_TEXT,
        relief="solid",
        bd=1,
        highlightthickness=1,
        highlightbackground=UI_BORDER,
        highlightcolor=UI_BLUE
    )
    entry.pack(fill="x", ipady=7)
    return entry

def _popup_header(parent, title, subtitle):
    head = tk.Frame(parent, bg=UI_NAVY, height=88)
    head.pack(fill="x")
    head.pack_propagate(False)
    tk.Label(head, text="SCAM-GUARD AI", bg=UI_NAVY, fg="#8DD8FF", font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=28, pady=(14, 0))
    tk.Label(head, text=title, bg=UI_NAVY, fg=UI_WHITE, font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=28)
    tk.Label(head, text=subtitle, bg=UI_NAVY, fg="#B8C7D9", font=("Segoe UI", 8)).pack(anchor="w", padx=28, pady=(0, 8))

# ============================================================
# SIGNUP, LOGIN & PASSWORD RECOVERY POPUPS
# ============================================================
def signup(role):
    signup_window = create_popup(f"{role} Signup", 470, 590)
    signup_window.configure(bg=UI_WHITE)
    _popup_header(signup_window, f"{role} Registration", "Create a secure account with email verification")

    form = tk.Frame(signup_window, bg=UI_WHITE)
    form.pack(fill="both", expand=True, pady=12)

    username_entry = _modern_entry(form, "Username")
    password_entry = _modern_entry(form, "Password", "*")
    confirm_password_entry = _modern_entry(form, "Confirm Password", "*")
    email_entry = _modern_entry(form, "Email Address")
    phone_entry = _modern_entry(form, "Phone Number")

    def register_user():
        global pending_signup
        username = username_entry.get().strip()
        password = password_entry.get().strip()
        confirm_password = confirm_password_entry.get().strip()
        email = email_entry.get().strip()
        phone = phone_entry.get().strip()

        if not all([username, password, confirm_password, email, phone]):
            messagebox.showerror("Validation Error", "Please fill all fields.", parent=signup_window)
            return
        if password != confirm_password:
            messagebox.showerror("Validation Error", "Passwords do not match.", parent=signup_window)
            return
        if not phone.isdigit() or len(phone) != 10:
            messagebox.showerror("Validation Error", "Enter a valid 10-digit phone number.", parent=signup_window)
            return
        if user_exists(username):
            messagebox.showerror("Registration Error", "Username already exists.", parent=signup_window)
            return

        pending_signup = {"username": username, "password": password, "email": email, "phone": phone, "role": role}
        otp = generate_otp()
        send_otp_email(email, otp)
        messagebox.showinfo("OTP Sent", f"Verification OTP sent to\n{email}", parent=signup_window)
        signup_window.destroy()
        verify_signup_otp_window()

    _modern_button(form, "Create Account", register_user, width=20, primary=True).pack(pady=14)

def verify_signup_otp_window():
    otp_window = create_popup("OTP Verification", 410, 330)
    otp_window.configure(bg=UI_WHITE)
    _popup_header(otp_window, "Verify Your Email", "Enter the six-digit OTP sent to your registered email")

    body = tk.Frame(otp_window, bg=UI_WHITE)
    body.pack(fill="both", expand=True, padx=35, pady=22)

    tk.Label(body, text="Verification Code", bg=UI_WHITE, fg=UI_TEXT, font=("Segoe UI", 10, "bold")).pack(anchor="w")
    otp_entry = tk.Entry(body, justify="center", font=("Segoe UI", 18, "bold"), bg="#F8FAFC", fg=UI_NAVY, relief="solid", bd=1)
    otp_entry.pack(fill="x", ipady=8, pady=(7, 18))

    def verify_signup_otp():
        global pending_signup
        if otp_expired():
            messagebox.showerror("Error", "OTP Expired. Please Signup Again.", parent=otp_window)
            otp_window.destroy()
            clear_otp()
            return
        if otp_entry.get().strip() != generated_otp:
            messagebox.showerror("Error", "Incorrect OTP.", parent=otp_window)
            return
        user_add(
            pending_signup["username"],
            hash_password(pending_signup["password"]),
            pending_signup["role"],
            pending_signup["email"],
            pending_signup["phone"]
        )
        messagebox.showinfo("Success", f'{pending_signup["role"]} Signup Successful.', parent=otp_window)
        pending_signup = {}
        clear_otp()
        otp_window.destroy()

    _modern_button(body, "Verify OTP", verify_signup_otp, width=18, primary=True).pack()

def login(role):
    global popup_window
    login_window = create_popup(f"{role} Login", 430, 500)
    login_window.configure(bg=UI_WHITE)
    _popup_header(login_window, f"{role} Login", "Access the Internship Scam Detection platform")

    body = tk.Frame(login_window, bg=UI_WHITE)
    body.pack(fill="both", expand=True, pady=15)

    username_entry = _modern_entry(body, "Username")
    password_entry = _modern_entry(body, "Password", "*")
    username_entry.focus_set()

    def on_close():
        global popup_window
        popup_window = None
        login_window.destroy()

    login_window.protocol("WM_DELETE_WINDOW", on_close)

    def verify_user(event=None):
        global popup_window
        username = username_entry.get().strip()
        password = password_entry.get().strip()

        if not username or not password:
            messagebox.showerror("Error", "Please fill all fields.", parent=login_window)
            return

        user = user_get(username)
        if user is None:
            messagebox.showerror("Error", "User Not Found", parent=login_window)
            return

        if user["password"] == hash_password(password) and user["role"] == role:
            login_window.destroy()
            popup_window = None
            if role == "Admin":
                save_admin_session(username)
                show_admin_buttons()
            else:
                show_user_buttons()
        else:
            messagebox.showerror("Error", "Invalid Username or Password", parent=login_window)

    login_window.bind("<Return>", verify_user)

    _modern_button(body, "Sign In", verify_user, width=20, primary=True).pack(pady=(16, 10))
    tk.Button(
        body, text="Forgot Password?", command=forgot_password,
        font=("Segoe UI", 9, "bold"), bg=UI_WHITE, fg=UI_BLUE,
        activeforeground=UI_BLUE_DARK, relief="flat", bd=0, cursor="hand2"
    ).pack()

def forgot_password():
    fp_window = create_popup("Forgot Password", 410, 300)
    fp_window.configure(bg=UI_WHITE)
    _popup_header(fp_window, "Reset Password", "We'll send a verification OTP to your registered email")

    body = tk.Frame(fp_window, bg=UI_WHITE)
    body.pack(fill="both", expand=True, padx=20, pady=20)
    username_entry = _modern_entry(body, "Username")

    def check_username():
        global forgot_username
        username = username_entry.get().strip()
        if not username:
            messagebox.showerror("Error", "Enter Username", parent=fp_window)
            return
        user = user_get(username)
        if user is None:
            messagebox.showerror("Error", "Username Not Found", parent=fp_window)
            return
        email = user.get("email", "")
        if not email:
            messagebox.showerror("Error", "No email registered for this account.", parent=fp_window)
            return
        forgot_username = username
        otp = generate_otp()
        send_otp_email(email, otp)
        messagebox.showinfo("OTP", f"OTP sent to\n{email}", parent=fp_window)
        fp_window.destroy()
        verify_forgot_otp_window()

    _modern_button(body, "Send Verification OTP", check_username, width=22, primary=True).pack(pady=10)

def verify_forgot_otp_window():
    otp_window = create_popup("OTP Verification", 410, 330)
    otp_window.configure(bg=UI_WHITE)
    _popup_header(otp_window, "Password Reset Verification", "Enter the OTP received in your email")

    body = tk.Frame(otp_window, bg=UI_WHITE)
    body.pack(fill="both", expand=True, padx=35, pady=22)
    tk.Label(body, text="One-Time Password", bg=UI_WHITE, fg=UI_TEXT, font=("Segoe UI", 10, "bold")).pack(anchor="w")
    otp_entry = tk.Entry(body, justify="center", font=("Segoe UI", 18, "bold"), bg="#F8FAFC", fg=UI_NAVY, relief="solid", bd=1)
    otp_entry.pack(fill="x", ipady=8, pady=(7, 18))

    def verify_forgot_otp():
        if otp_expired():
            messagebox.showerror("Error", "OTP Expired", parent=otp_window)
            otp_window.destroy()
            clear_otp()
            return
        if otp_entry.get().strip() != generated_otp:
            messagebox.showerror("Error", "Incorrect OTP", parent=otp_window)
            return
        clear_otp()
        otp_window.destroy()
        reset_password_window()

    _modern_button(body, "Verify & Continue", verify_forgot_otp, width=20, primary=True).pack()

def reset_password_window():
    reset = create_popup("Reset Password", 430, 380)
    reset.configure(bg=UI_WHITE)
    _popup_header(reset, "Create New Password", "Choose a new password for your account")

    body = tk.Frame(reset, bg=UI_WHITE)
    body.pack(fill="both", expand=True, pady=18)
    new_pw = _modern_entry(body, "New Password", "*")
    confirm_pw = _modern_entry(body, "Confirm Password", "*")

    def update_password():
        if not new_pw.get() or not confirm_pw.get():
            messagebox.showerror("Error", "Fill all fields", parent=reset)
            return
        if new_pw.get() != confirm_pw.get():
            messagebox.showerror("Error", "Passwords Do Not Match", parent=reset)
            return
        if user_update_password(forgot_username, hash_password(new_pw.get())):
            messagebox.showinfo("Success", "Password Updated Successfully", parent=reset)
            reset.destroy()
        else:
            messagebox.showerror("Error", "Password Update Failed", parent=reset)

    _modern_button(body, "Update Password", update_password, width=20, primary=True).pack(pady=12)

# ============================================================
# DASHBOARD SHELL & ROLE SCREENS
# ============================================================
def _build_shell(role):
    global current_role, header_frame, content_frame
    current_role = role

    for widget in main.winfo_children():
        try:
            widget.destroy()
        except Exception:
            pass

    main.configure(bg=UI_BG)
    main_area = tk.Frame(main, bg=UI_BG)
    main_area.pack(side="left", fill="both", expand=True)

    header_frame = tk.Frame(main_area, bg=UI_WHITE, height=82)
    header_frame.pack(fill="x")
    header_frame.pack_propagate(False)

    left_header = tk.Frame(header_frame, bg=UI_WHITE)
    left_header.pack(side="left", padx=28, pady=16)

    tk.Label(left_header, text="Internship Scam Detection", bg=UI_WHITE, fg=UI_TEXT, font=("Segoe UI", 18, "bold")).pack(anchor="w")
    tk.Label(left_header, text="AI-powered NLP preprocessing, MarianMT embeddings and SLIM classification", bg=UI_WHITE, fg=UI_MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(3, 0))

    role_box = tk.Frame(header_frame, bg="#EAF2FB")
    role_box.pack(side="right", padx=28, pady=22)
    tk.Label(role_box, text=f"  {role}  ", bg="#EAF2FB", fg=UI_BLUE_DARK, font=("Segoe UI", 9, "bold")).pack(padx=4, pady=4)

    content_frame = tk.Frame(main_area, bg=UI_BG)
    content_frame.pack(fill="both", expand=True, padx=28, pady=24)
    return content_frame

def _create_output_panel(parent, height=14):
    panel = tk.Frame(parent, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1)
    top = tk.Frame(panel, bg=UI_CARD)
    top.pack(fill="x", padx=16, pady=(13, 5))
    tk.Label(top, text="SYSTEM OUTPUT", bg=UI_CARD, fg=UI_BLUE_DARK, font=("Segoe UI", 12, "bold")).pack(side="left")

    output = Text(
        panel, height=height, font=("Times", 13), bg="#F8FAFC", fg=UI_TEXT,
        relief="flat", bd=0, wrap="word", padx=12, pady=10
    )
    scroll = Scrollbar(output)
    output.configure(yscrollcommand=scroll.set)
    output.pack(fill="both", expand=True, padx=12, pady=(0, 12))
    return panel, output

def show_admin_buttons():
    global text
    _build_shell("Admin")
    _clear_frame(content_frame)

    cards = tk.Frame(content_frame, bg=UI_BG)
    cards.pack(fill="x")

    _card(cards, "ROLE", "Administrator", "Full dataset & model training access", UI_BLUE).pack(side="left", fill="both", expand=True, padx=(0, 8))
    _card(cards, "FEATURE ENGINE", "MarianMT", "Transformer text embeddings", UI_CYAN).pack(side="left", fill="both", expand=True, padx=8)
    _card(cards, "CLASSIFIER", "SLIM", "Proposed ensemble classifier", UI_SUCCESS).pack(side="left", fill="both", expand=True, padx=8)
    _card(cards, "BENCHMARKS", "KNN • LDA • MLP", "Comparative evaluation", "#8A63D2").pack(side="left", fill="both", expand=True, padx=(8, 0))

    tk.Label(content_frame, text="Administration & Model Development", bg=UI_BG, fg=UI_TEXT, font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(24, 10))

    quick = tk.Frame(content_frame, bg=UI_BG)
    quick.pack(fill="x")

    actions = [
        ("Upload Dataset", uploadDataset, "#E0F2FE", "#0369A1"),
        ("Preprocessing", Preprocess_Dataset_button, "#ECFEFF", "#0E7490"),
        ("Feature Extraction", feature_extraction_button, "#E0E7FF", "#3730A3"),
        ("Existing 1 (KNN)", existing_classifier1_button, "#FEF3C7", "#B45309"),
        ("Existing 2 (LDA)", existing_classifier2_button, "#FFEDD5", "#C2410C"),
        ("Existing 3 (MLP)", existing_classifier3_button, "#FFE4E6", "#BE123C"),
        ("Proposed (SLIM)", proposed_classifier_button, "#D1FAE5", "#047857"),
        ("Comparison Graph", graph_button, "#E0F2FE", "#1D4ED8"),
        ("Logout", logout, "#FEE2E2", "#B91C1C")
    ]

    for i, (label, command, bg_c, fg_c) in enumerate(actions):
        r, c = divmod(i, 5)
        btn = _modern_button(quick, label, command, width=18, bg_color=bg_c, fg_color=fg_c)
        btn.grid(row=r, column=c, padx=5, pady=5, sticky="ew")

    for c in range(5):
        quick.grid_columnconfigure(c, weight=1)

    output_panel, text = _create_output_panel(content_frame, height=14)
    output_panel.pack(fill="both", expand=True, pady=(18, 0))

def show_user_buttons():
    global text
    _build_shell("User")
    _clear_frame(content_frame)

    cards = tk.Frame(content_frame, bg=UI_BG)
    cards.pack(fill="x")

    _card(cards, "MODE", "Scam Detection", "Evaluate internship postings", UI_BLUE).pack(side="left", fill="both", expand=True, padx=(0, 8))
    _card(cards, "EMBEDDINGS", "MarianMT", "Helsinki-NLP/opus-mt-en-fr", UI_CYAN).pack(side="left", fill="both", expand=True, padx=8)
    _card(cards, "MODEL", "SLIM Classifier", "Trained fraud detection model", "#8A63D2").pack(side="left", fill="both", expand=True, padx=8)
    _card(cards, "TARGET", "is_fake_posting", "Legitimate vs Scam Posting", UI_SUCCESS).pack(side="left", fill="both", expand=True, padx=(8, 0))

    tk.Label(content_frame, text="Internship Posting Verification Workspace", bg=UI_BG, fg=UI_TEXT, font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(24, 10))

    workspace = tk.Frame(content_frame, bg=UI_BG)
    workspace.pack(fill="both", expand=True)

    action_card = tk.Frame(workspace, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1)
    action_card.pack(side="left", fill="y", padx=(0, 12))
    action_card.configure(width=310)
    action_card.pack_propagate(False)

    tk.Label(action_card, text="Prediction", bg=UI_CARD, fg=UI_TEXT, font=("Segoe UI", 15, "bold")).pack(anchor="w", padx=22, pady=(24, 4))
    tk.Label(
        action_card,
        text="Run scam detection on Test.csv using\nthe trained SLIM Classifier and\nMarianMT text representations.",
        bg=UI_CARD, fg=UI_MUTED, justify="left", font=("Segoe UI", 9)
    ).pack(anchor="w", padx=22, pady=(0, 22))

    _modern_button(
        action_card, "▣  Run Scam Prediction", prediction_button,
        width=24, bg_color="#D1FAE5", fg_color="#047857"
    ).pack(padx=22, fill="x")

    _modern_button(
        action_card, "Logout", logout,
        width=24, bg_color="#FEE2E2", fg_color="#B91C1C"
    ).pack(padx=22, pady=(15, 0), fill="x")

    output_panel, text = _create_output_panel(workspace, height=22)
    output_panel.pack(side="left", fill="both", expand=True)

def _landing_screen():
    for widget in main.winfo_children():
        try:
            widget.destroy()
        except Exception:
            pass

    main.configure(bg=UI_BG)

    hero = tk.Frame(main, bg=UI_NAVY, height=180)
    hero.pack(fill="x")
    hero.pack_propagate(False)

    tk.Label(hero, text="SCAM-GUARD AI  |  RECRUITMENT INTEGRITY", bg=UI_NAVY, fg="#8DD8FF", font=("Segoe UI", 11, "bold")).pack(pady=(30, 5))
    tk.Label(hero, text="Internship Scam Detection", bg=UI_NAVY, fg=UI_WHITE, font=("Segoe UI", 28, "bold")).pack()
    tk.Label(hero, text="AI-powered NLP preprocessing, MarianMT feature extraction and SLIM classification", bg=UI_NAVY, fg="#C9D8E8", font=("Segoe UI", 10)).pack(pady=(6, 0))

    center = tk.Frame(main, bg=UI_BG)
    center.pack(fill="both", expand=True)

    tk.Label(center, text="Secure Access", bg=UI_BG, fg=UI_TEXT, font=("Segoe UI", 18, "bold")).pack(pady=(30, 5))
    tk.Label(center, text="Choose an account type to continue", bg=UI_BG, fg="black", font=("times", 10)).pack(pady=(0, 20))

    access = tk.Frame(center, bg=UI_BG)
    access.pack()

    cards = [
        ("ADMIN", "Manage datasets, NLP preprocessing, model training and evaluation",
         lambda: login("Admin"), lambda: signup("Admin")),
        ("USER", "Run internship scam prediction and view classification results",
         lambda: login("User"), lambda: signup("User"))
    ]

    for title, desc, login_cmd, signup_cmd in cards:
        card = tk.Frame(access, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, width=330, height=245)
        card.pack(side="left", padx=12)
        card.pack_propagate(False)

        tk.Label(card, text=title, bg=UI_CARD, fg=UI_BLUE_DARK, font=("Segoe UI", 13, "bold")).pack(pady=(24, 5))
        tk.Label(card, text=desc, bg=UI_CARD, fg=UI_MUTED, font=("Segoe UI", 9), wraplength=270, justify="center").pack(padx=20, pady=(0, 18))

        _modern_button(card, f"{title} Login", login_cmd, width=20, primary=True).pack(pady=4)
        _modern_button(card, f"{title} Signup", signup_cmd, width=20, primary=False).pack(pady=4)

    footer = tk.Frame(main, bg="#E9EFF6", height=48)
    footer.pack(fill="x", side="bottom")
    footer.pack_propagate(False)
    tk.Label(footer, text="Internship Scam Detection", bg="#E9EFF6", fg="black", font=("Segoe UI", 8)).pack(pady=15)

def logout():
    global current_role
    current_role = None
    clear_admin_session()
    _landing_screen()

def close():
    try:
        env.close()
    except Exception:
        pass
    main.destroy()

# ============================================================
# MAIN WINDOW INITIALIZATION
# ============================================================
main = tk.Tk()
main.title("Internship Scam Detection")
main.configure(bg=UI_BG)

screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
window_width = min(1440, max(1100, screen_width - 80))
window_height = min(900, max(700, screen_height - 100))
main.geometry(f"{window_width}x{window_height}")
main.minsize(1100, 700)

# Auto-login Admin if remembered, otherwise show Home/Landing screen
if load_admin_session():
    show_admin_buttons()
else:
    _landing_screen()

main.protocol("WM_DELETE_WINDOW", close)
main.mainloop()