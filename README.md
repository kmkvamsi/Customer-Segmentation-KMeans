# Customer Segmentation Using K-Means Clustering

## Project Overview

This project uses **Machine Learning and RFM (Recency, Frequency, Monetary) analysis** to segment customers based on their purchasing behaviour.

The objective is to identify different customer groups so businesses can develop targeted marketing strategies, improve customer retention, and identify high-value customers.

## Dataset

- **Dataset:** UCI Online Retail Dataset
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail)
- Original transactions: 541,909
- Cleaned transactions: 392,692
- Customers analyzed: 4,338

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- K-Means Clustering
- StandardScaler

## Project Workflow

1. **Data Loading:** Loaded and inspected the Online Retail dataset.
2. **Data Cleaning:** Removed duplicate records, missing customer IDs, cancelled invoices, and invalid transactions.
3. **Exploratory Data Analysis:** Analyzed sales trends, top-selling products, revenue by country, and customer spending.
4. **Feature Engineering:** Calculated RFM features:
   - Recency: Days since the customer's last purchase.
   - Frequency: Number of unique invoices.
   - Monetary: Total amount spent by the customer.
5. **Data Preprocessing:** Applied log transformation and StandardScaler.
6. **Model Training:** Implemented K-Means clustering and evaluated different values of K using the Elbow Method and Silhouette Score.
7. **Customer Segmentation:** Analyzed the resulting clusters and assigned business-friendly segment names.

## Model Evaluation

The project evaluated cluster counts from K=2 to K=10.

| Metric           | Selected K=4 |
| ---------------- | -----------: |
| Inertia          |      3939.05 |
| Silhouette Score |       0.3375 |

K=4 was selected to provide four actionable customer groups, although K=2 achieved a higher Silhouette Score of 0.4328.

## Customer Segments

| Segment                   | Business Interpretation                                  |
| ------------------------- | -------------------------------------------------------- |
| Champions                 | Recent, frequent, high-spending customers                |
| Inactive Customers        | Customers who have not purchased recently                |
| Recent Customers          | Recently active customers with growth potential          |
| Potential Loyal Customers | Customers with moderate purchasing activity and spending |

## Project Structure

```text
Customer-Segmentation/
│
├── data/
│   └── raw/
│       └── Online Retail.xlsx
│
├── outputs/
│   ├── cleaned_transactions.csv
│   ├── customer_rfm.csv
│   ├── segmented_customers.csv
│   ├── customer_segments_named.csv
│   ├── cluster_summary.csv
│   ├── elbow_method.png
│   ├── silhouette_scores.png
│   ├── cluster_distribution.png
│   ├── rfm_cluster_comparison.png
│   └── customer_segments.png
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── clustering.py
│   └── visualization.py
│
├── main.py
├── requirements.txt
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Customer-Segmentation
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the UCI Online Retail dataset and place `Online Retail.xlsx` inside:

```text
data/raw/
```

### 5. Run the project

```bash
python main.py
```

Generated datasets, reports, and visualizations will be saved in the `outputs/` directory.

## Business Applications

- Identify high-value customers.
- Improve customer retention.
- Design targeted marketing campaigns.
- Encourage repeat purchases.
- Develop personalized customer offers.

## Future Improvements

- Deploy an interactive customer segmentation dashboard.
- Experiment with alternative clustering algorithms.
- Automate customer segmentation for new transactions.
- Develop personalized product recommendations.
