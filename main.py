
from src.data_loader import load_data
from src.data_cleaning import clean_data, save_data
from src.eda import perform_eda
from src.feature_engineering import create_rfm_features
from src.clustering import run_clustering
from src.visualization import analyze_clusters


def main():

    print("\n" + "=" * 60)
    print("       CUSTOMER SEGMENTATION USING K-MEANS")
    print("=" * 60)

 
    print("\n[1/6] Loading dataset...")
    df = load_data()

     
    print("\n[2/6] Cleaning dataset...")
    cleaned_df = clean_data(df)
    save_data(cleaned_df)

    
    print("\n[3/6] Performing EDA...")
    perform_eda()

    
    print("\n[4/6] Creating RFM features...")
    create_rfm_features()

  
    print("\n[5/6] Training K-Means model...")
    run_clustering()

    
    print("\n[6/6] Analyzing customer segments...")
    analyze_clusters()

    print("\n" + "=" * 60)
    print("       PROJECT EXECUTED SUCCESSFULLY!")
    print("=" * 60)
    print("\nCheck the outputs folder for datasets and visualizations.")


if __name__ == "__main__":
    main()
