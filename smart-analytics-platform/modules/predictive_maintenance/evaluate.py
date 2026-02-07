from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

def evaluate_model(model_path, X_test, y_test):
    """
    Evaluates the trained model on test data.
    TODO: Add visualization for Confusion Matrix using Seaborn.
    """
    model = joblib.load(model_path)
    predictions = model.predict(X_test)
    
    print("--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    return predictions

if __name__ == "__main__":
    from preprocess import load_and_preprocess
    
    try:
        _, X_test, _, y_test, _ = load_and_preprocess('data/raw/maintenance_data.csv')
        evaluate_model('modules/predictive_maintenance/model.pkl', X_test, y_test)
    except FileNotFoundError:
        print("Error: Model or data not found.")
