from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def create_pca_visualization(
    df: pd.DataFrame,
    cue: str,
    model_name: str,
    output_path: str,
):
    """
    Visualize semantic distributions of association words using
    Sentence-BERT embeddings and PCA.
    """
    required_columns = {"cue", "word", "condition"}

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    target = df[df["cue"] == cue].copy()

    if target.empty:
        raise ValueError(f'Cue "{cue}" was not found.')

    # Remove duplicate words within each condition
    target = target.drop_duplicates(
        subset=["word", "condition"]
    ).reset_index(drop=True)

    print(f"Loading model: {model_name}")

    model = SentenceTransformer(model_name)

    print(f"Encoding {len(target)} words...")

    embeddings = model.encode(
        target["word"].tolist(),
        show_progress_bar=True,
    )

    # Standardization before PCA
    embeddings_scaled = StandardScaler().fit_transform(embeddings)

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings_scaled)

    target["PC1"] = reduced[:, 0]
    target["PC2"] = reduced[:, 1]

    print(
        "Explained variance ratio:",
        pca.explained_variance_ratio_,
    )

    plt.figure(figsize=(10, 7))

    for condition, group in target.groupby("condition"):
        plt.scatter(
            group["PC1"],
            group["PC2"],
            label=condition,
            alpha=0.65,
        )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title(f"Semantic Distribution of Association Words: {cue}")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output, dpi=300)
    plt.close()

    print(f"Saved: {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize association words using Sentence-BERT and PCA."
    )

    parser.add_argument(
        "input_csv",
        help="Input CSV file",
    )

    parser.add_argument(
        "--cue",
        required=True,
        help="Cue word to visualize",
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Sentence-BERT model name or local model path",
    )

    parser.add_argument(
        "--output",
        default="assets/pca_example.png",
        help="Output image path",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    create_pca_visualization(
        df=df,
        cue=args.cue,
        model_name=args.model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
