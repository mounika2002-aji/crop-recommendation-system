import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle


def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Normalize expected column names
    expected_cols = {
        "N": "N",
        "P": "P",
        "K": "K",
        "temperature": "temperature",
        "humidity": "humidity",
        "ph": "ph",
        "rainfall": "rainfall",
        "label": "label",
    }
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    return df


def build_label_mapping() -> dict:
    # Dynamic mapping based on actual CSV labels
    return {
        "apple": 1, "banana": 2, "blackgram": 3, "chickpea": 4, "coconut": 5,
        "coffee": 6, "cotton": 7, "grapes": 8, "jute": 9, "kidneybeans": 10,
        "lentil": 11, "maize": 12, "mango": 13, "mothbeans": 14, "mungbean": 15,
        "muskmelon": 16, "orange": 17, "papaya": 18, "pigeonpeas": 19,
        "pomegranate": 20, "rice": 21, "watermelon": 22
    }


def train_and_save(
    csv_path: str = "Crop_recommendation (7).csv",
    model_out: str = "model.pkl",
    stand_out: str = "standscaler.pkl",
    minmax_out: str = "minmaxscaler.pkl",
):
    print(f"Loading dataset from {csv_path}...")
    df = load_dataset(csv_path)
    print(f"Dataset loaded: {df.shape}")

    X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]].astype(float)
    y_raw = df["label"].astype(str).str.lower()

    label_map = build_label_mapping()
    print(f"Unique labels in dataset: {sorted(y_raw.unique())}")
    
    # Ensure all labels are in mapping
    missing_labels = set(y_raw.unique()) - set(label_map.keys())
    if missing_labels:
        print(f"Warning: Missing labels in mapping: {missing_labels}")
        # Add missing labels with sequential numbers
        next_id = max(label_map.values()) + 1
        for label in sorted(missing_labels):
            label_map[label] = next_id
            next_id += 1
        print(f"Added {len(missing_labels)} missing labels to mapping")

    y = y_raw.map(label_map).astype(int)
    print(f"Training samples: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    minmax = MinMaxScaler()
    X_train_minmax = minmax.fit_transform(X_train)
    X_test_minmax = minmax.transform(X_test)

    standard = StandardScaler()
    X_train_final = standard.fit_transform(X_train_minmax)
    X_test_final = standard.transform(X_test_minmax)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    print("Training model...")
    model.fit(X_train_final, y_train)

    # Basic sanity check accuracy
    accuracy = model.score(X_test_final, y_test)
    print(f"Model accuracy: {accuracy:.3f}")

    print(f"Saving model to {model_out}...")
    with open(model_out, "wb") as f:
        pickle.dump(model, f)
    print(f"Saving standard scaler to {stand_out}...")
    with open(stand_out, "wb") as f:
        pickle.dump(standard, f)
    print(f"Saving minmax scaler to {minmax_out}...")
    with open(minmax_out, "wb") as f:
        pickle.dump(minmax, f)
    print("Training completed successfully!")


if __name__ == "__main__":
    train_and_save()


