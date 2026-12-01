from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def shannon_entropy(frequencies: np.ndarray) -> float:
    """
    Calculate Shannon entropy from frequency counts.

    Parameters
    ----------
    frequencies : np.ndarray
        Frequency counts of generated words.

    Returns
    -------
    float
        Shannon entropy in bits.
    """
    frequencies = np.asarray(frequencies, dtype=float)

    if frequencies.sum() == 0:
        return 0.0

    probabilities = frequencies / frequencies.sum()
    probabilities = probabilities[probabilities > 0]

    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_entropy_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate entropy for each cue and condition.
    """
    required_columns = {"cue", "word", "condition", "frequency"}

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    results = []

    for (cue, condition), group in df.groupby(["cue", "condition"]):
        entropy = shannon_entropy(group["frequency"].to_numpy())

        results.append(
            {
                "cue": cue,
                "condition": condition,
                "entropy": entropy,
                "total_responses": int(group["frequency"].sum()),
                "unique_words": int(group["word"].nunique()),
            }
        )

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate Shannon entropy of association-word distributions."
    )
    parser.add_argument("input_csv", help="Input CSV file")
    parser.add_argument(
        "--output",
        default="entropy_results.csv",
        help="Output CSV file",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    result = calculate_entropy_by_group(df)

    output_path = Path(args.output)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(result)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
