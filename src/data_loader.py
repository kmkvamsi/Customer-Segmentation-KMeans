
import pandas as pd
from pathlib import Path


#directory
BASE_DIR = Path(__file__).resolve().parent.parent


DATA_PATH = BASE_DIR / "data" / "raw" / "Online Retail.xlsx"


def load_data():
    """Load the Online Retail dataset."""

    df = pd.read_excel(DATA_PATH)

    print("\nDataset loaded successfully!")
    print("-" * 50)

    return df


def inspect_data(df):
    """Display basic information about the dataset."""

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nDataset Information:")
    df.info()

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())


if __name__ == "__main__":
    df = load_data()
    inspect_data(df)
