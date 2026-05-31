import pandas as pd
import os

def load_and_validate_csv(csv_path, aspect_name):
    """
    Load a CSV file for a specific aspect (food, interior, service).
    Expected columns: 'text', 'label'
    Label can be: 'positive'/'negative' OR 1/0
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"ERROR CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError(f"ERROR CSV must contain 'text' and 'label' columns. Found: {list(df.columns)}")
    
    def normalize_label(label):
        if isinstance(label, str):
            label = label.strip().lower()
            if label in ['positive', 'pos', '1', 'good', 'great']:
                return 1
            elif label in ['negative', 'neg', '0', 'bad', 'terrible']:
                return 0
            else:
                raise ValueError(f"Unknown label string: '{label}' in {csv_path}")
        elif label == 1 or label == 0:
            return int(label)
        else:
            raise ValueError(f"Invalid label value: {label} (type: {type(label)})")

    df['label'] = df['label'].apply(normalize_label)
    
    print(f"    Loaded {len(df)} {aspect_name} reviews from {csv_path}")
    print(f"    Label distribution: {df['label'].value_counts().to_dict()}")
    
    return df

FOOD_CSV = "food_reviews.csv"
INTERIOR_CSV = "interior_reviews.csv"
SERVICE_CSV = "service_reviews.csv"

try:
    food_df = load_and_validate_csv(FOOD_CSV, "food")
    interior_df = load_and_validate_csv(INTERIOR_CSV, "interior")
    service_df = load_and_validate_csv(SERVICE_CSV, "service")
    
    food_df.to_csv("food_reviews_clean.csv", index=False)
    interior_df.to_csv("interior_reviews_clean.csv", index=False)
    service_df.to_csv("service_reviews_clean.csv", index=False)
    
    print("\n All datasets loaded and cleaned successfully!")
    
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)