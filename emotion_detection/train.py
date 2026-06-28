import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from preprocessing import preprocess_text

def train_model():
    dataset_path = "dataset/gujarati_emotion_dataset_5000.csv"
    model_dir = "models"
    model_path = os.path.join(model_dir, "emotion_model.pkl")

    if not os.path.exists(dataset_path):
        print(f"Error: Clean dataset not found at {dataset_path}. Please run clean_dataset.py first.")
        return

    print("=== Loading Clean Dataset ===")
    df = pd.read_csv(dataset_path)
    print(f"Dataset Loaded: {len(df)} rows.")

    print("\n=== Preprocessing Text (Tokenization, Stopword Removal, Normalization) ===")
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    # Filter out empty texts after preprocessing
    initial_len = len(df)
    df = df[df['clean_text'].str.strip() != ""]
    final_len = len(df)
    if initial_len - final_len > 0:
        print(f"Filtered out {initial_len - final_len} rows that became empty after preprocessing.")

    # Split features and labels
    X = df['clean_text']
    y = df['emotion']

    print("\n=== Splitting Train/Test Sets (80/20 split) ===")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training Samples: {len(X_train)}")
    print(f"Testing Samples: {len(X_test)}")

    print("\n=== Feature Extraction: TF-IDF Vectorization ===")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), token_pattern=r'\S+')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("\n=== Model Training: Support Vector Machine (SVM) ===")
    # Using RBF kernel with class_weight='balanced' to handle any slight class imbalance
    clf = SVC(kernel='linear', C=1.0, class_weight='balanced', probability=True, random_state=42)
    clf.fit(X_train_vec, y_train)

    print("\n=== Model Evaluation ===")
    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save components
    os.makedirs(model_dir, exist_ok=True)
    model_data = {
        'vectorizer': vectorizer,
        'model': clf
    }
    joblib.dump(model_data, model_path)
    print(f"\nModel and Vectorizer saved successfully to {model_path}")

if __name__ == "__main__":
    train_model()
