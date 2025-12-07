from catboost import CatBoostRegressor
import pickle
def train_model(X_train, y_train, X_val, y_val, cat_features):
    print("Training model...")
    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.1,
        depth=6,
        loss_function='RMSE',
        verbose=100,
        cat_features=cat_features
    )


    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=100
    )
    return model

def save_artifacts(model, feature_names, target_cols, subdistricts):
    """บันทึกโมเดลและ Metadata"""
    print("Saving model artifacts...")
    model.save_model('data/models/bangkok_traffy_model.cbm')

    metadata = {
        'feature_names': feature_names,
        'target_cols': target_cols,
        'subdistricts': subdistricts
    }
    with open('data/models/model_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    print("Saved successfully.")
