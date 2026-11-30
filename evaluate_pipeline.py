import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from model_pipeline import load_and_preprocess, build_strength_dataset, _build_text_column

def evaluate_strength_model(csv_path="Dataset1/archive (1)/case_files_total.csv", sample_frac=0.05):
    print(f"Loading and preprocessing dataset (sample_frac={sample_frac})...")
    df = load_and_preprocess(csv_path=csv_path, sample_frac=sample_frac)
    
    print("Building strength dataset (strong/weak mapping)...")
    training_df = build_strength_dataset(df)
    
    texts = _build_text_column(training_df)
    y = training_df["strength_label"].values
    
    print(f"Total valid samples after processing: {len(y)}")
    
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)
    
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )
    
    print("Training Logistic Regression model...")
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)
    
    # We map 'strong' to the positive class for precision/recall/f1
    pos_label = "strong" if "strong" in np.unique(y) else np.unique(y)[0]
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    precision = precision_score(y_test, y_test_pred, pos_label=pos_label, average='binary', zero_division=0)
    recall = recall_score(y_test, y_test_pred, pos_label=pos_label, average='binary', zero_division=0)
    f1 = f1_score(y_test, y_test_pred, pos_label=pos_label, average='binary', zero_division=0)
    
    print("\n" + "="*50)
    print("LOGISTIC REGRESSION - CASE OUTCOME PREDICTION")
    print("="*50)
    print(f"Training Accuracy : {train_acc:.2%}")
    print(f"Test Accuracy     : {test_acc:.2%}")
    print(f"Precision (Strong): {precision:.2f}")
    print(f"Recall (Strong)   : {recall:.2f}")
    print(f"F1 Score (Strong) : {f1:.2f}")
    print("\nDetailed Classification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))
    print("="*50)

if __name__ == "__main__":
    evaluate_strength_model(sample_frac=0.05)
