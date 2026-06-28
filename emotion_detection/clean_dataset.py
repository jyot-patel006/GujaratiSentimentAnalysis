import os
import pandas as pd

def clean_data():
    raw_path = "dataset.csv"
    output_dir = "dataset"
    output_path = os.path.join(output_dir, "gujarati_emotion_dataset.csv")

    if not os.path.exists(raw_path):
        print(f"Error: Raw dataset not found at {raw_path}")
        return

    print("=== Loading Dataset ===")
    df = pd.read_csv(raw_path)
    print(f"Initial Shape: {df.shape}")

    print("\n=== Removing Speech-related Columns ===")
    # Retain only text and style
    df_clean = df[['text', 'style']].copy()
    
    print("=== Renaming 'style' to 'emotion' ===")
    df_clean.rename(columns={'style': 'emotion'}, inplace=True)

    print("=== Converting Emotion Labels to Lowercase ===")
    df_clean['emotion'] = df_clean['emotion'].str.lower().str.strip()

    print("\n=== Checking for Nulls, Duplicates, and Empty Text ===")
    
    # 1. Null values
    null_text = df_clean['text'].isnull().sum()
    null_emotion = df_clean['emotion'].isnull().sum()
    print(f"Null text count: {null_text}")
    print(f"Null emotion count: {null_emotion}")
    
    # 2. Empty text entries (whitespace only)
    empty_text_mask = df_clean['text'].apply(lambda x: str(x).strip() == "" if pd.notnull(x) else True)
    empty_text_count = empty_text_mask.sum()
    print(f"Empty/whitespace-only text count: {empty_text_count}")

    # Remove nulls/empty text
    df_clean = df_clean[~empty_text_mask]
    df_clean.dropna(subset=['text', 'emotion'], inplace=True)

    # 3. Duplicate rows
    duplicates_count = df_clean.duplicated().sum()
    print(f"Duplicate rows count: {duplicates_count}")
    df_clean.drop_duplicates(inplace=True)

    print(f"Shape after cleaning: {df_clean.shape}")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    df_clean.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Cleaned dataset saved successfully to {output_path}")

    # Class distribution analysis
    print("\n=== Class Distribution ===")
    counts = df_clean['emotion'].value_counts()
    percentages = df_clean['emotion'].value_counts(normalize=True) * 100

    distribution_df = pd.DataFrame({
        'Count': counts,
        'Percentage (%)': percentages
    })
    print(distribution_df)

    print("\n=== Balance Recommendation & Data Augmentation ===")
    max_count = counts.max()
    min_count = counts.min()
    ratio = min_count / max_count

    print(f"Ratio of min class ({counts.idxmin()}): max class ({counts.idxmax()}): {ratio:.2f}")
    if ratio >= 0.75:
        print("Recommendation: The dataset is relatively well-balanced.")
    elif ratio >= 0.50:
        print("Recommendation: The dataset is moderately imbalanced. Standard ML algorithms (like SVM) with class weighting should perform fine.")
    else:
        print("Recommendation: The dataset is highly imbalanced.")
        print("Data Augmentation/Sampling Techniques suggested:")
        print("  1. Back-translation (Gujarati -> English -> Gujarati) to generate paraphrased text.")
        print("  2. Class-weight adjustment during model training (e.g. class_weight='balanced' in SVM).")
        print("  3. Synonym replacement using WordNet/word embeddings for Gujarati.")
        print("  4. SMOTE (Synthetic Minority Over-sampling Technique) on vector representations.")

if __name__ == "__main__":
    clean_data()
