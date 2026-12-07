
import pandas as pd
from pathlib import Path

from src.data_loader import load_data

# Output file pathhhh
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "outputs" / "cleaned_transactions.csv"


def clean_data(df):

    print("\nOriginal Dataset Shape:", df.shape)

    
    df = df.drop_duplicates()

     
    df = df.dropna(subset=["CustomerID"])

   
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.startswith("C")]

 
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

 
    df["CustomerID"] = df["CustomerID"].astype(int)

 
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    print("\nData Cleaning Completed!")
    print("Cleaned Dataset Shape:", df.shape)
    print("Missing Values:", df.isnull().sum().sum())
    print("Duplicate Records:", df.duplicated().sum())

    return df


def save_data(df):

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCleaned dataset saved successfully!")


if __name__ == "__main__":

    df = load_data()
    cleaned_df = clean_data(df)
    save_data(cleaned_df)
