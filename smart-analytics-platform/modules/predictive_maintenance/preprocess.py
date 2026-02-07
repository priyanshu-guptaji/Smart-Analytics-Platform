import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(file_path):
    """
    Loads raw data and performs basic preprocessing.
    TODO: Add handling for missing values.
    TODO: Implement feature engineering (e.g., rolling averages).
    """
    df = pd.read_csv(file_path)
    
    # Drop non-feature columns
    X = df.drop(['machine_id', 'failure'], axis=1)
    y = df['failure']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

if __name__ == "__main__":
    # Test loading
    try:
        X_train, X_test, y_train, y_test, _ = load_and_preprocess('data/raw/maintenance_data.csv')
        print("Preprocessing successful. Train shape:", X_train.shape)
    except FileNotFoundError:
        print("Error: Raw data not found. Run data_generator.py first.")
