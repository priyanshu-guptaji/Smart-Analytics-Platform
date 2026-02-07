import pandas as pd
import numpy as np
import os

def generate_synthetic_data(output_path='data/raw/maintenance_data.csv'):
    """
    Generates a synthetic dataset for predictive maintenance.
    Features: Temperature, Pressure, Vibration, Operating_Hours
    Target: Failure (Binary)
    """
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'machine_id': np.arange(1, n_samples + 1),
        'temperature': np.random.normal(70, 10, n_samples),
        'pressure': np.random.normal(100, 15, n_samples),
        'vibration': np.random.normal(5, 2, n_samples),
        'operating_hours': np.random.randint(100, 5000, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Simple logic for failure: high temp and high vibration increase failure chance
    failure_prob = (0.3 * (df['temperature'] > 85) + 
                    0.4 * (df['vibration'] > 8) + 
                    0.2 * (df['operating_hours'] > 4000))
    
    df['failure'] = (failure_prob + np.random.random(n_samples) > 0.8).astype(int)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset created at: {output_path}")

if __name__ == "__main__":
    generate_synthetic_data()
