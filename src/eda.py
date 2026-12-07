
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_transactions.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

sns.set_theme(style="whitegrid")


def perform_eda():

    df = pd.read_csv(DATA_PATH)

    # Convert InvoiceDate into datetime
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    print("\nDataset Overview")
    print("-" * 40)
    print(df.describe())

    # 1. Top 10 selling products
    top_products = df.groupby("Description")["Quantity"].sum()
    top_products = top_products.nlargest(10)

    plt.figure(figsize=(10, 6))
    top_products.sort_values().plot(kind="barh")
    plt.title("Top 10 Selling Products")
    plt.xlabel("Quantity Sold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_products.png")
    plt.close()

    # 2. Revenue by country
    country_revenue = df.groupby("Country")["TotalAmount"].sum()
    country_revenue = country_revenue.nlargest(10)

    plt.figure(figsize=(10, 6))
    country_revenue.sort_values().plot(kind="barh")
    plt.title("Top 10 Countries by Revenue")
    plt.xlabel("Revenue")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "country_revenue.png")
    plt.close()

    # 3. Monthly sales trend
    df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    monthly_sales = df.groupby("Month")["TotalAmount"].sum()

    plt.figure(figsize=(12, 6))
    monthly_sales.plot(marker="o")
    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_sales.png")
    plt.close()

    # 4. Top 10 customers by spending
    top_customers = df.groupby("CustomerID")["TotalAmount"].sum()
    top_customers = top_customers.nlargest(10)

    plt.figure(figsize=(10, 6))
    top_customers.sort_values().plot(kind="barh")
    plt.title("Top 10 Customers by Spending")
    plt.xlabel("Total Spending")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_customers.png")
    plt.close()

    # 5. Distribution of transaction amounts
    plt.figure(figsize=(10, 6))
    sns.histplot(df["TotalAmount"], bins=50, kde=True)
    plt.title("Transaction Amount Distribution")
    plt.xlabel("Transaction Amount")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "amount_distribution.png")
    plt.close()

    print("\nEDA completed successfully!")
    print("Visualizations saved in outputs/")


if __name__ == "__main__":
    perform_eda()
