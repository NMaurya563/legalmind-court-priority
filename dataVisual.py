import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from courtcase_system import load_dataset, clean_dataset


def prepare_data() -> pd.DataFrame:
    """
    Load the raw dataset and apply the same cleaning rules
    used for training and retrieval.
    """
    raw_df = load_dataset()
    clean_df = clean_dataset(raw_df)
    return clean_df


def plot_label_distribution(df: pd.DataFrame) -> None:
    """
    Bar plot of label frequencies.
    """
    if "label" not in df.columns:
        print("Column 'label' not found; skipping label distribution plot.")
        return

    plt.figure(figsize=(10, 6))
    order = df["label"].value_counts().index
    sns.countplot(data=df, y="label", order=order)
    plt.title("Label Distribution")
    plt.xlabel("Count")
    plt.ylabel("Label")
    plt.tight_layout()
    plt.show()


def plot_case_category_distribution(df: pd.DataFrame) -> None:
    """
    Bar plot of case_category frequencies.
    """
    if "case_category" not in df.columns:
        print("Column 'case_category' not found; skipping case_category plot.")
        return

    plt.figure(figsize=(10, 6))
    order = df["case_category"].value_counts().index
    sns.countplot(data=df, y="case_category", order=order)
    plt.title("Case Category Distribution")
    plt.xlabel("Count")
    plt.ylabel("Case Category")
    plt.tight_layout()
    plt.show()


def plot_text_length_distributions(df: pd.DataFrame) -> None:
    """
    Histograms of case_info and judgement text lengths (in characters).
    """
    # Ensure length columns exist (clean_dataset normally creates them)
    if "len_info" not in df.columns:
        df["len_info"] = df.get("case_info", "").fillna("").astype(str).str.len()
    if "len_judg" not in df.columns:
        df["len_judg"] = df.get("judgement", "").fillna("").astype(str).str.len()

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    sns.histplot(df["len_info"], bins=30, kde=False)
    plt.title("case_info Length Distribution")
    plt.xlabel("Characters")
    plt.ylabel("Count")

    plt.subplot(1, 2, 2)
    sns.histplot(df["len_judg"], bins=30, kde=False, color="orange")
    plt.title("judgement Length Distribution")
    plt.xlabel("Characters")
    plt.ylabel("Count")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    sns.set(style="whitegrid")

    data = prepare_data()
    print(f"Cleaned dataset shape: {data.shape}")

    plot_label_distribution(data)
    plot_case_category_distribution(data)
    plot_text_length_distributions(data)

    print(data)