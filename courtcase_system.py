import pandas as pd
from typing import Tuple, List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import LabelEncoder


# Adjust this path if your CSV is stored in a subfolder.
# For your current project, the file is at Dataset1/archive (1)/case_files_total.csv
DEFAULT_CSV_PATH = "Dataset1/archive (1)/case_files_total.csv"


def load_dataset(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """
    Load the raw court case dataset.
    Adjust `csv_path` if your CSV is not in the current working directory.
    """
    df = pd.read_csv(csv_path)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply a series of simple noise filters and return a cleaned dataframe
    suitable for supervised training and retrieval.
    """
    # Basic length features
    df = df.copy()

    # Safely compute lengths even if some columns are missing
    if "case_info" in df.columns:
        df["len_info"] = df["case_info"].fillna("").astype(str).str.len()
    else:
        df["len_info"] = 0

    if "judgement" in df.columns:
        df["len_judg"] = df["judgement"].fillna("").astype(str).str.len()
    else:
        df["len_judg"] = 0

    if "proof_sentence" in df.columns:
        df["len_proof"] = df["proof_sentence"].fillna("").astype(str).str.len()
    else:
        df["len_proof"] = 0

    # Minimal text in both case_info and judgement
    no_case_text = (df["len_info"] < 50) & (df["len_judg"] < 50)

    # Completely empty text
    no_text_at_all = (df["len_info"] == 0) & (df["len_judg"] == 0)

    # Missing or empty label
    if "label" in df.columns:
        missing_label = df["label"].isna() | (df["label"].astype(str).str.strip() == "")
    else:
        missing_label = False

    # Very short proof sentence (if present)
    bad_proof = df["len_proof"] < 10

    # Duplicate names or duplicate text
    dup_name = df["name"].duplicated(keep="first") if "name" in df.columns else False
    dup_text = False
    if "case_info" in df.columns and "judgement" in df.columns:
        dup_text = (
            df["case_info"].fillna("").astype(str).duplicated(keep="first")
            & df["judgement"].fillna("").astype(str).duplicated(keep="first")
        )

    bad_rows = no_case_text | no_text_at_all | bad_proof | dup_name | dup_text | missing_label

    clean = df[~bad_rows].reset_index(drop=True)
    return clean


def _build_text_column(df: pd.DataFrame) -> pd.Series:
    """
    Combine case_info and judgement into a single text field for retrieval / classification.
    """
    return (
        df.get("case_info", "").fillna("").astype(str)
        + " "
        + df.get("judgement", "").fillna("").astype(str)
    )


def build_search_index(
    df: pd.DataFrame, max_features: int = 50000
) -> Tuple[TfidfVectorizer, Any, pd.DataFrame]:
    """
    Build a TF-IDF based semantic search index over the cleaned dataset.

    Returns:
        vectorizer: fitted TfidfVectorizer
        doc_matrix: sparse matrix of document vectors
        df: the same dataframe (for convenience)
    """
    texts = _build_text_column(df)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
    )
    doc_matrix = vectorizer.fit_transform(texts)

    return vectorizer, doc_matrix, df


def search_similar_cases(
    query: str,
    vectorizer: TfidfVectorizer,
    doc_matrix: Any,
    df: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    Given a free-text query, return the top_k most similar cases
    ranked by cosine similarity over TF-IDF vectors.
    """
    query_vec = vectorizer.transform([query])
    scores = linear_kernel(query_vec, doc_matrix).flatten()

    top_indices = scores.argsort()[::-1][:top_k]
    results = df.iloc[top_indices].copy()
    results["similarity_score"] = scores[top_indices]
    return results


def train_label_classifier(
    df: pd.DataFrame,
    max_features: int = 50000,
) -> Dict[str, Any]:
    """
    Train a simple text classifier on the `label` column using TF-IDF + Logistic Regression.
    """
    if "label" not in df.columns:
        raise ValueError("Dataframe does not contain a 'label' column required for classification.")

    texts = _build_text_column(df)
    labels = df["label"].astype(str)

    # If there is only one class, a classifier cannot be trained.
    if labels.nunique() < 2:
        raise ValueError("Need at least two distinct labels to train a classifier.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)

    clf = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
        multi_class="auto",
    )
    clf.fit(X, y)

    return {
        "vectorizer": vectorizer,
        "label_encoder": label_encoder,
        "classifier": clf,
    }


def detect_label_noise(
    df: pd.DataFrame,
    model: Dict[str, Any],
    prob_threshold: float = 0.9,
) -> pd.DataFrame:
    """
    Use a trained classifier to flag potentially noisy labels:
    rows where the predicted class (with high confidence) disagrees with the original label.
    """
    if "label" not in df.columns:
        raise ValueError("Dataframe does not contain a 'label' column required for noise detection.")

    texts = _build_text_column(df)
    labels = df["label"].astype(str).values

    vectorizer: TfidfVectorizer = model["vectorizer"]
    label_encoder: LabelEncoder = model["label_encoder"]
    clf: LogisticRegression = model["classifier"]

    X = vectorizer.transform(texts)
    proba = clf.predict_proba(X)
    pred_indices = proba.argmax(axis=1)
    pred_labels = label_encoder.inverse_transform(pred_indices)
    pred_confidence = proba.max(axis=1)

    disagreement = pred_labels != labels
    high_conf_disagreement = disagreement & (pred_confidence >= prob_threshold)

    noisy_df = df[high_conf_disagreement].copy()
    noisy_df["pred_label"] = pred_labels[high_conf_disagreement]
    noisy_df["pred_confidence"] = pred_confidence[high_conf_disagreement]

    return noisy_df


if __name__ == "__main__":
    # Example end-to-end usage on a single CSV.
    # Adjust DEFAULT_CSV_PATH or pass a different path to `load_dataset` as needed.
    raw_df = load_dataset()
    print(f"Loaded {len(raw_df)} raw rows.")

    clean_df = clean_dataset(raw_df)
    print(f"After cleaning: {len(clean_df)} rows remain.")

    # Build retrieval index
    search_vectorizer, search_matrix, search_df = build_search_index(clean_df)

    # Train classifier (if labels are available)
    if "label" in clean_df.columns:
        clf_model = train_label_classifier(clean_df)
        noisy_labels_df = detect_label_noise(clean_df, clf_model, prob_threshold=0.9)
        print(f"Potential noisy label rows: {len(noisy_labels_df)}")
    else:
        clf_model = None
        print("No 'label' column found; skipping classifier training.")

    # Simple interactive search example
    example_query = "land dispute regarding property ownership"
    results = search_similar_cases(
        example_query,
        search_vectorizer,
        search_matrix,
        search_df,
        top_k=5,
    )
    print("Top 5 similar cases for example query:")
    print(results[["name", "case_category", "case_type", "similarity_score"]].head())

