
from data_ingestion import load_data
from data_prep import clean_and_process_data, feature_engineering,split_data
from ml import train_model,save_artifacts
from visualization import visualize_results

def main():
    # ==========================================
    # PHASE 1: Data Ingestion
    # ==========================================
    print("--- Starting Phase 1: Data Ingestion ---")
    # สมมติว่าไฟล์ CSV ได้มาจาก API แล้ว หรือเปลี่ยนเป็นฟังก์ชัน call_api() ที่นี่
    df = load_data('./Bangkok Traffy.csv')

    # ==========================================
    # PHASE 2: Data Preparation
    # ==========================================
    print("\n--- Starting Phase 2: Data Preparation ---")
    # Cleaning & Processing
    df_clean = clean_and_process_data(df)

    # Feature Engineering   
    daily_data = feature_engineering(df_clean)

    # Splitting Data
    train_df, val_df, test_df, feature_cols, target_cols = split_data(daily_data)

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
    # PHASE 4: Visualization
    # ==========================================
    print("\n--- Starting Phase 4: Visualization ---")
    visualize_results(model, X_test, y_test, target_cols)

    print("\nAll pipeline steps completed successfully.")

if __name__ == "__main__":
    main()
