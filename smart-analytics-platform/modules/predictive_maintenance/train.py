from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def train_baseline_model(X_train, y_train, model_path='modules/predictive_maintenance/model.pkl'):
    """
    Trains a baseline Random Forest model.
    TODO: Students can experiment with different hyperparameters or models (XGBoost).
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Save model
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")
    return model

if __name__ == "__main__":
    from preprocess import load_and_preprocess
    import joblib # Adding missing import locally for this script
    
    try:
        X_train, _, y_train, _, _ = load_and_preprocess('data/raw/maintenance_data.csv')
        train_baseline_model(X_train, y_train)
    except FileNotFoundError:
        print("Error: Required data not found.")
