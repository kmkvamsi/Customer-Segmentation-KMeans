
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_transactions.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def perform_eda():

    df = pd.read_csv(DATA_PATH)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    print("\nDataset Overview")
    print("-" * 40)
    print(df.describe())

    top_products = df.groupby("Description")["Quantity"].sum().nlargest(10)

    plt.figure(figsize=(10, 6))
    top_products.sort_values().plot(kind="barh")
    plt.title("Top 10 Selling Products")
    plt.xlabel("Quantity Sold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_products.png")
    plt.close()

    country_revenue = df.groupby("Country")["TotalAmount"].sum().nlargest(10)

    plt.figure(figsize=(10, 6))
    country_revenue.sort_values().plot(kind="barh")
    plt.title("Top 10 Countries by Revenue")
    plt.xlabel("Revenue")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "country_revenue.png")
    plt.close()

    monthly_sales = df.groupby(df["InvoiceDate"].dt.to_period("M"))["TotalAmount"].sum()

    plt.figure(figsize=(10, 6))
    monthly_sales.plot(marker="o")
    plt.title("Monthly Sales")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_sales.png")
    plt.close()

    top_customers = df.groupby("CustomerID")["TotalAmount"].sum().nlargest(10)

    plt.figure(figsize=(10, 6))
    top_customers.sort_values().plot(kind="barh")
    plt.title("Top 10 Customers")
    plt.xlabel("Revenue")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_customers.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    df["TotalAmount"].plot(kind="hist", bins=50)
    plt.title("Transaction Amount Distribution")
    plt.xlabel("Transaction Amount")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "amount_distribution.png")
    plt.close()

    print("\nEDA completed successfully!")
    print("Visualizations saved in outputs/")


if __name__ == "__main__":
    perform_eda()
