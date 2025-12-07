from src.dataIngestion import load_data
from src.dataPrep import clean_and_process_data, feature_engineering, split_data
from src.ml import train_model, save_artifacts
from src.visualization import visualize_results

import pandas as pd
from catboost import CatBoostRegressor


def main():
    # ==========================================
    # PHASE 1: Data Ingestion
    # ==========================================
    print("--- Starting Phase 1: Data Ingestion ---")
    df = load_data('./data/raw/bangkok_traffy.csv')

    # ==========================================
    # PHASE 2: Data Preparation
    # ==========================================
    print("\n--- Starting Phase 2: Data Preparation ---")
    # Cleaning & Processing
    df_clean = clean_and_process_data(df)

    # Feature Engineering
    daily_data = feature_engineering(df_clean)



    # Splitting Data
    clean_data = pd.read_csv('data/processed/prep1.csv')
    train_df, val_df, test_df, feature_cols, target_cols = split_data(clean_data)

    # Prepare X, y matrices
    X_train = train_df[feature_cols]
    y_train = train_df[target_cols]
    X_val = val_df[feature_cols]
    y_val = val_df[target_cols]
    X_test = test_df[feature_cols]
    y_test = test_df[target_cols]

    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}, Test shape: {X_test.shape}")

    # ==========================================
    # PHASE 3: Data ML (Training & Evaluation)
    # ==========================================
    print("\n--- Starting Phase 3: Machine Learning ---")
    cat_features = ['subdistrict'] # กำหนดคอลัมน์ที่เป็น Category

    model = train_model(X_train, y_train, X_val, y_val, cat_features)

    # Save Model & Metadata
    save_artifacts(
        model,
        feature_names=feature_cols,
        target_cols=target_cols,
        subdistricts=X_train['subdistrict'].unique().tolist()
    )

    # ==========================================
    # PHASE 4: Model are now ready to use
    # ==========================================
    model = CatBoostRegressor()
    model.load_model('data/models/bangkok_traffy_model.cbm')


    print("\nAll pipeline steps completed successfully.")

if __name__ == "__main__":
    main()
