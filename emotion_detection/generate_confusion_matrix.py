import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from preprocessing import preprocess_text

def main():
    dataset_path = "dataset/gujarati_emotion_dataset_5000.csv"
    model_path = os.path.join("models", "emotion_model.pkl")

    if not os.path.exists(dataset_path):
        print(f"Error: Dataset {dataset_path} not found.")
        return
        
    if not os.path.exists(model_path):
        print(f"Error: Model {model_path} not found.")
        return

    print("=== Loading Dataset ===")
    df = pd.read_csv(dataset_path)

    print("=== Preprocessing Text ===")
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    # Filter out empty texts after preprocessing (just like in train.py)
    df = df[df['clean_text'].str.strip() != ""]

    X = df['clean_text']
    y = df['emotion']

    print("=== Splitting Data ===")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("=== Loading Model Models ===")
    model_data = joblib.load(model_path)
    vectorizer = model_data['vectorizer']
    clf = model_data['model']

    print("=== Transforming and Predicting ===")
    X_test_vec = vectorizer.transform(X_test)
    y_pred = clf.predict(X_test_vec)

    print("=== Generating Confusion Matrix Figure ===")
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
    
    # Plot using seaborn
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=clf.classes_, 
                yticklabels=clf.classes_)
    plt.title('Emotion Detection Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    plt.tight_layout()
    output_img = "confusion_matrix.png"
    plt.savefig(output_img)
    plt.close()
    
    print(f"\nConfusion matrix figure saved successfully as {output_img}")

if __name__ == "__main__":
    main()
