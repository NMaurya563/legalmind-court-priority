from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier

from model_pipeline import load_and_preprocess, _build_text_column

def assign_priority(text: str) -> str:
    """
    Heuristic rule to assign High/Medium/Low priority based on legal keywords.
    This acts as the ground truth for training the Decision Tree.
    """
    text = str(text).lower()
    high_keywords = ['urgent', 'bail', 'stay', 'injunction', 'murder', 'death', 'life', 'habeas corpus', 'anticipatory']
    medium_keywords = ['property', 'divorce', 'custody', 'fraud', 'compensation', 'dispute', 'contract']
    
    if any(k in text for k in high_keywords):
        return 'High'
    elif any(k in text for k in medium_keywords):
        return 'Medium'
    else:
        return 'Low'


def train_priority_decision_tree(
    df: pd.DataFrame,
    max_features: int = 10000,
    max_depth: int = 6,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Trains a Decision Tree on the dataset to predict Case Priority.
    """
    texts = _build_text_column(df)
    
    # Generate labels using the heuristic keyword mapping
    y = texts.apply(assign_priority).values
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 1),
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)
    
    clf = DecisionTreeClassifier(
        criterion='entropy', 
        max_depth=max_depth, 
        random_state=random_state,
        class_weight='balanced'
    )
    clf.fit(X, y)
    
    return {
        "vectorizer": vectorizer,
        "classifier": clf,
        "classes": list(clf.classes_)
    }


def predict_case_priority(
    model: Dict[str, Any],
    case_info: str,
    judgement: str = "",
) -> Dict[str, Any]:
    """
    Given case text, predict the priority (High, Medium, Low) and return probability distribution.
    """
    text = f"{case_info or ''} {judgement or ''}".strip()
    if not text:
        raise ValueError("At least one of case_info or judgement must be non-empty.")

    vectorizer: TfidfVectorizer = model["vectorizer"]
    clf: DecisionTreeClassifier = model["classifier"]

    X_query = vectorizer.transform([text])
    
    pred_idx = clf.predict(X_query)[0]
    proba = clf.predict_proba(X_query)[0]
    
    classes = clf.classes_
    probs = {str(cls): round(float(p * 100.0), 2) for cls, p in zip(classes, proba)}

    return {
        "predicted_priority": str(pred_idx),
        "probabilities_percent": probs
    }


def ensure_trained_priority_model(
    csv_path: str = "Dataset1/archive (1)/case_files_total.csv",
    sample_frac: Optional[float] = 0.05, # Use 5% of data so startup is fast
) -> Dict[str, Any]:
    """
    Loads dataset, creates priority labels, and trains the model for use in API.
    """
    df = load_and_preprocess(csv_path=csv_path, sample_frac=sample_frac)
    model = train_priority_decision_tree(df)
    return model
