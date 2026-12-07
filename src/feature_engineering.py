
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "outputs" / "cleaned_transactions.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "customer_rfm.csv"


def create_rfm_features():

     
    df = pd.read_csv(INPUT_PATH)

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

  
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

     
    rfm = df.groupby("CustomerID").agg({

        "InvoiceDate": lambda x: (reference_date - x.max()).days,

        "InvoiceNo": "nunique",

        "TotalAmount": "sum"

    })

 
    rfm.rename(columns={

        "InvoiceDate": "Recency",
        "InvoiceNo": "Frequency",
        "TotalAmount": "Monetary"

    }, inplace=True)

    
    rfm.to_csv(OUTPUT_PATH)

    print("\nRFM Feature Engineering Completed!")
    print("-" * 45)

    print("\nCustomer RFM Dataset:")
    print(rfm.head())

    print("\nRFM Dataset Shape:")
    print(rfm.shape)

    print("\nStatistical Summary:")
    print(rfm.describe())

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    create_rfm_features()
