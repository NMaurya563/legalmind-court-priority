import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from model_pipeline import load_and_preprocess, _build_text_column

def assign_priority(text):
    text = str(text).lower()
    high_keywords = ['urgent', 'bail', 'stay', 'injunction', 'murder', 'death', 'life', 'habeas corpus', 'anticipatory']
    medium_keywords = ['property', 'divorce', 'custody', 'fraud', 'compensation', 'dispute', 'contract']
    
    if any(k in text for k in high_keywords):
        return 'High'
    elif any(k in text for k in medium_keywords):
        return 'Medium'
    else:
        return 'Low'

def evaluate_decision_tree_priority(csv_path="Dataset1/archive (1)/case_files_total.csv", sample_frac=0.05):
    print(f"Loading dataset (sample_frac={sample_frac})...")
    df = load_and_preprocess(csv_path=csv_path, sample_frac=sample_frac)
    
    texts = _build_text_column(df)
    
    print("Generating synthetic 'priority' labels based on legal keywords...")
    df['priority'] = texts.apply(assign_priority)
    y = df['priority'].values
    
    print(f"Priority distribution: High={sum(y=='High')}, Medium={sum(y=='Medium')}, Low={sum(y=='Low')}")
    print(f"Total valid samples: {len(y)}")
    
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 1),
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)
    
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("Training Decision Tree model...")
    # Using entropy and max_depth=6 as specified in the target metrics
    clf = DecisionTreeClassifier(criterion='entropy', max_depth=6, random_state=42)
    clf.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    # Calculate average node impurity (entropy)
    avg_entropy = np.mean(clf.tree_.impurity)
    
    # Get top features
    feature_names = vectorizer.get_feature_names_out()
    importances = clf.feature_importances_
    top_indices = importances.argsort()[::-1][:5]
    top_features = [feature_names[i] for i in top_indices]
    
    print("\n" + "="*50)
    print("TF-IDF + DECISION TREE - CASE PRIORITY CLASSIFICATION")
    print("="*50)
    print(f"Training Accuracy       : {train_acc:.2%}")
    print(f"Test (Class) Accuracy   : {test_acc:.2%}")
    print(f"Tree Depth              : {clf.tree_.max_depth}")
    print(f"Top Features            : {', '.join(top_features)}")
    print(f"Entropy (avg per node)  : {avg_entropy:.4f}")
    print("="*50)

if __name__ == "__main__":
    evaluate_decision_tree_priority(sample_frac=0.05)
