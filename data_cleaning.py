from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent


def resolve_data_path(filename: str) -> Path:
    # Review dataset may exist with different names in this project.
    candidates = [filename]
    if filename == "final_review_dataset.csv":
        candidates.extend(["features_reviews.csv", "clean_reviews.csv"])

    for name in candidates:
        data_path = BASE_DIR / "data" / name
        root_path = BASE_DIR / name
        if data_path.exists():
            return data_path
        if root_path.exists():
            return root_path

    raise FileNotFoundError(
        f"Missing dataset: {filename} (checked data/ and project root with fallbacks)"
    )


def main() -> None:
    input_path = resolve_data_path("final_review_dataset.csv")
    df = pd.read_csv(input_path)

    # Basic cleaning for dashboard/model readiness.
    df = df.drop_duplicates().copy()
    df.columns = [str(c).strip() for c in df.columns]

    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    categorical_cols = df.select_dtypes(exclude=["number"]).columns
    for col in categorical_cols:
        if df[col].isna().any():
            mode_val = df[col].mode()
            fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)

    if "rating" in df.columns:
        df["rating"] = df["rating"].clip(1, 5)

    output_dir = BASE_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "final_review_dataset_cleaned.csv"
    df.to_csv(output_path, index=False)

    # Keep compatibility with existing app fallback candidates.
    compat_path = BASE_DIR / "clean_reviews.csv"
    df.to_csv(compat_path, index=False)

    print(f"Input rows: {len(pd.read_csv(input_path))}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Saved cleaned dataset to: {output_path}")
    print(f"Saved compatibility copy to: {compat_path}")


if __name__ == "__main__":
    main()
