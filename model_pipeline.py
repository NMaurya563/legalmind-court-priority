"""
Model training and inference pipeline for legal case strength prediction.

This module trains a binary text classifier that predicts whether a case is
`strong` or `weak` from free-form legal text (`case_info` + `judgement`).

Why this design:
- TF-IDF converts legal text into sparse numeric features that are fast to train
  and easy to inspect.
- Logistic Regression is a strong baseline for high-dimensional sparse text and
  provides probability outputs needed by API consumers.
- Class balancing helps when strong/weak label frequencies are uneven.

Mathematical behavior (high-level):
- TF-IDF assigns each token weight ~ term_frequency * inverse_document_frequency.
- Logistic Regression learns a linear decision function z = w^T x + b and maps it
  to probabilities with sigmoid/softmax through `predict_proba`.
"""

from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from courtcase_system import (
    DEFAULT_CSV_PATH,
    load_dataset,
    clean_dataset,
    _build_text_column,
)


def load_and_preprocess(
    csv_path: str = DEFAULT_CSV_PATH,
    sample_frac: Optional[float] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load the raw CSV and apply the existing cleaning rules.

    Optionally down-sample the cleaned dataset with `sample_frac`
    to keep local experiments manageable on very large files.

    Parameters
    ----------
    csv_path:
        Dataset path used by `load_dataset`.
    sample_frac:
        Optional fraction in (0, 1) to sub-sample data for faster local runs.
    random_state:
        Reproducibility seed used during sampling.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with normalized string labels.

    Raises
    ------
    ValueError
        If the cleaned dataframe does not include a `label` column.
    """
    df_raw = load_dataset(csv_path)
    df_clean = clean_dataset(df_raw)

    if sample_frac is not None and 0.0 < sample_frac < 1.0:
        df_clean = df_clean.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)

    if "label" not in df_clean.columns:
        raise ValueError("Expected a 'label' column in the dataset for outcome prediction.")

    # Ensure label is treated as string categories
    df_clean["label"] = df_clean["label"].astype(str).str.strip()
    return df_clean


def _map_label_to_strength(label: str) -> Optional[str]:
    """
    Convert raw label text to a normalized binary label: `strong` or `weak`.
    Returns None when the label cannot be confidently mapped.

    Mapping strategy:
    - Exact canonical labels first (`strong`, `weak`, and common typo `week`).
    - Marker dictionaries for frequent outcome terms.
    - Substring fallback for partially matched legal phrasing.

    Returning None for uncertain values avoids injecting noisy targets into
    supervised training.
    """
    normalized = str(label).strip().lower()
    normalized = " ".join(normalized.split())

    if normalized in {"strong", "week"}:
        return "strong" if normalized == "strong" else "weak"
    if normalized == "weak":
        return "weak"

    strong_markers = {
        "1",
        "true",
        "win",
        "won",
        "allowed",
        "allow",
        "accepted",
        "grant",
        "granted",
        "favour",
        "favor",
        "in favor",
    }
    weak_markers = {
        "0",
        "false",
        "lose",
        "lost",
        "dismiss",
        "dismissed",
        "reject",
        "rejected",
        "deny",
        "denied",
        "weak",
    }

    if normalized in strong_markers:
        return "strong"
    if normalized in weak_markers:
        return "weak"

    if any(marker in normalized for marker in ("allow", "grant", "accept", "favour", "favor", "win")):
        return "strong"
    if any(marker in normalized for marker in ("dismiss", "reject", "deny", "lose")):
        return "weak"

    return None


def build_strength_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a supervised dataset with normalized target values (`strong`/`weak`).

    This function is intentionally strict:
    - Drops rows where label mapping is uncertain.
    - Enforces that both classes exist, since binary classifiers cannot train
      on single-class targets.
    """
    out_df = df.copy()
    out_df["strength_label"] = out_df["label"].astype(str).apply(_map_label_to_strength)
    out_df = out_df.dropna(subset=["strength_label"]).reset_index(drop=True)

    if out_df.empty:
        raise ValueError(
            "No labels could be mapped to strong/weak. "
            "Please check the source `label` values in your dataset."
        )
    if out_df["strength_label"].nunique() < 2:
        raise ValueError(
            "Need at least two classes (strong and weak) after label mapping to train the model."
        )
    return out_df


def train_decision_tree_model(
    df: pd.DataFrame,
    max_features: int = 20000,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train a Logistic Regression classifier on combined legal text to predict
    case strength (`strong` or `weak`).

    Notes
    -----
    Function name is historical (`train_decision_tree_model`), but the current
    implementation intentionally uses Logistic Regression because it generally
    performs well on sparse TF-IDF vectors and gives stable probability scores.

    Model setup:
    - Features: TF-IDF over unigrams + bigrams, English stop-word removal.
    - Split: train/test with optional stratification for class proportion safety.
    - Classifier: LogisticRegression with class balancing and increased max_iter.

    Returns
    -------
    Dict[str, Any]
        Bundle containing fitted vectorizer, classifier, class labels, and
        holdout test accuracy.
    """
    training_df = build_strength_dataset(df)
    texts = _build_text_column(training_df)
    y = training_df["strength_label"].values

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)

    score = clf.score(X_test, y_test) if X_test.shape[0] > 0 else np.nan

    return {
        "vectorizer": vectorizer,
        "classifier": clf,
        "labels": np.unique(y),
        "test_score": float(score),
    }


def predict_win_probabilities(
    model: Dict[str, Any],
    case_info: str,
    judgement: str = "",
) -> Dict[str, float]:
    """
    Given case text, return predicted class probabilities as percentages.

    Input text is built from `case_info` + `judgement` so callers can provide
    either field or both. The output dictionary always includes both keys
    (`strong`, `weak`) to keep downstream API contracts stable.
    """
    text = f"{case_info or ''} {judgement or ''}".strip()
    if not text:
        raise ValueError("At least one of case_info or judgement must be non-empty.")

    vectorizer: TfidfVectorizer = model["vectorizer"]
    clf: LogisticRegression = model["classifier"]

    X_query = vectorizer.transform([text])
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_query)[0]
        classes = clf.classes_
        probs = {str(cls): round(float(p * 100.0), 2) for cls, p in zip(classes, proba)}
    else:
        # Fallback: hard prediction only
        pred = clf.predict(X_query)[0]
        probs = {str(pred): 100.0}

    # Always return both keys so API consumers get stable output.
    probs = {
        "strong": probs.get("strong", 0.0),
        "weak": probs.get("weak", 0.0),
    }

    return probs


def ensure_trained_model(
    csv_path: str = DEFAULT_CSV_PATH,
    sample_frac: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Convenience helper used by the REST API module.

    Loads and preprocesses the dataset, then trains the Logistic Regression model and
    returns the model bundle.
    """
    df = load_and_preprocess(csv_path=csv_path, sample_frac=sample_frac)
    model = train_decision_tree_model(df)
    return model

