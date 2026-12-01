from pathlib import Path
import argparse

import pandas as pd


def calculate_precision_recall(
    predicted_words: set[str],
    human_words: set[str],
) -> tuple[float, float]:
    """
    Calculate precision and recall using human responses as reference.
    """
    if not predicted_words:
        precision = 0.0
    else:
        precision = len(predicted_words & human_words) / len(predicted_words)

    if not human_words:
        recall = 0.0
    else:
        recall = len(predicted_words & human_words) / len(human_words)

    return precision, recall


def evaluate_conditions(
    df: pd.DataFrame,
    human_condition: str = "human",
) -> pd.DataFrame:
    """
    Compare each LLM condition with human association words.
    """
    required_columns = {"cue", "word", "condition"}

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    results = []

    for cue, cue_df in df.groupby("cue"):
        human_words = set(
            cue_df.loc[
                cue_df["condition"] == human_condition,
                "word",
            ]
        )

        conditions = [
            condition
            for condition in cue_df["condition"].unique()
            if condition != human_condition
        ]

        for condition in conditions:
            predicted_words = set(
                cue_df.loc[
                    cue_df["condition"] == condition,
                    "word",
                ]
            )

            precision, recall = calculate_precision_recall(
                predicted_words,
                human_words,
            )

            results.append(
                {
                    "cue": cue,
                    "condition": condition,
                    "precision": precision,
                    "recall": recall,
                    "matched_words": len(predicted_words & human_words),
                    "generated_unique_words": len(predicted_words),
                    "human_unique_words": len(human_words),
                }
            )

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate Precision and Recall against human responses."
    )
    parser.add_argument("input_csv", help="Input CSV file")
    parser.add_argument(
        "--output",
        default="precision_recall_results.csv",
        help="Output CSV file",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    result = evaluate_conditions(df)

    output_path = Path(args.output)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(result)

    if not result.empty:
        print("\nMean scores")
        print(
            result.groupby("condition")[["precision", "recall"]]
            .mean()
            .round(3)
        )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
