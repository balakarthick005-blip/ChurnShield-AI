
from pathlib import Path
import pandas as pd

# Find the project directory from this script's location.
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"


def inspect_csv(file_path: Path) -> None:
    """Print a basic audit of one CSV file."""
    print("\n" + "=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    # Read the CSV without changing the original file.
    df = pd.read_csv(file_path)

    print(f"\nShape: {df.shape}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())

    print(f"\nDuplicate rows: {df.duplicated().sum()}")

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nNumeric summary:")
    print(df.describe(include="number").to_string())


def main() -> None:
    if not RAW_DIR.exists():
        print(f"Dataset folder not found: {RAW_DIR}")
        return

    csv_files = sorted(RAW_DIR.rglob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in: {RAW_DIR}")
        print("Check whether your files were extracted and copied correctly.")
        return

    print(f"Found {len(csv_files)} CSV file(s).")

    for file_path in csv_files:
        try:
            inspect_csv(file_path)
        except Exception as exc:
            print(f"\nCould not inspect {file_path.name}: {exc}")


if __name__ == "__main__":
    main()
