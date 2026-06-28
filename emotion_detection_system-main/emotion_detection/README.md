# Gujarati Emotion Detection from Text using Machine Learning

This repository implements a text-based machine learning pipeline to classify Gujarati text into six primary emotions: **Happy, Sad, Anger, Fear, Surprise, and Disgust**.

The project uses a cleaned and expanded dataset containing **4,998 records** (balanced at exactly 833 records per class) generated via grammatical combination templates mirroring the semantic patterns of the original Gujarati dataset.

---

## 📂 Project Structure

```text
emotion_detection/
│
├── dataset/
│   ├── gujarati_emotion_dataset.csv     # Cleaned base Gujarati emotion dataset (540 records)
│   └── gujarati_emotion_dataset_5000.csv # Expanded & balanced Gujarati emotion dataset (4,998 records)
│
├── models/
│   └── emotion_model.pkl                # Trained TF-IDF + SVM pipeline (trained on expanded data)
│
├── preprocessing.py                      # Gujarati text cleaning & preprocessing logic
├── clean_dataset.py                      # Data cleaning script (Kaggle dataset -> Text/Emotion)
├── expand_dataset.py                     # Dataset expansion and class balancing script (540 -> 4,998 records)
├── train.py                              # SVM Model training & evaluation script
├── predict.py                            # CLI prediction tool
├── app.py                                # Interactive Streamlit Dashboard
│
├── requirements.txt                      # Project dependencies
└── README.md                             # Documentation
```

---

## 🛠️ Machine Learning Pipeline

```text
Gujarati Text → Preprocessing (Normalization, Tokenization, Stopwords) → TF-IDF → SVM Classifier → Emotion Prediction
```

### 1. Text Preprocessing (`preprocessing.py`)
- **Normalization**: Filters out non-Gujarati characters, including English alphabets, numbers, and special symbols, preserving only the Gujarati Unicode character block (`\u0A80` to `\u0AFF`).
- **Tokenization**: Splits sentences into word tokens.
- **Stopword Removal**: Removes highly frequent, non-informative words like 'છે', 'અને', 'તો', 'પણ', 'જ', 'હતું', etc. using a custom dictionary of Gujarati stopwords.

### 2. Feature Extraction
- **TF-IDF Vectorization** (`train.py`): Extracts unigrams and bigrams with a maximum of 5,000 features.

### 3. Model Training
- **Support Vector Machine (SVM)** (`train.py`): Trained with a linear kernel and balanced class weights on the expanded 4,998-record dataset.

---

## 🚀 Execution Instructions

### 1. Install Dependencies
Ensure you have a Python environment setup, then run:
```bash
pip install -r requirements.txt
```

### 2. Clean the Dataset
```bash
python clean_dataset.py
```
This processes the raw Kaggle dataset, filters out audio attributes, and outputs the cleaned `dataset/gujarati_emotion_dataset.csv` (540 records).

### 3. Expand the Dataset
```bash
python expand_dataset.py
```
Uses a grammar-compliant combinatorics engine to expand the 540 records to a perfectly balanced dataset of **4,998 records** (833 records per class), saved as `dataset/gujarati_emotion_dataset_5000.csv`.

### 4. Train the Model
```bash
python train.py
```
Preprocesses the text data, performs the train/test split (80/20), trains the model, outputs evaluation metrics, and saves the pipeline to `models/emotion_model.pkl`.

### 5. Interactive Command Line Prediction
```bash
python predict.py "હું આજે બહુ જ ખુશ છું!"
```
Or run `python predict.py` without arguments to enter interactive console mode.

### 6. Launch the Web Application
```bash
streamlit run app.py
```
This opens an interactive Streamlit UI in your web browser.

---

## 📊 Dataset & Model Performance

### Class Distribution (Total: 4,998 rows)
- **Happy**: 833 samples (16.67%)
- **Disgust**: 833 samples (16.67%)
- **Anger**: 833 samples (16.67%)
- **Surprise**: 833 samples (16.67%)
- **Sad**: 833 samples (16.67%)
- **Fear**: 833 samples (16.67%)

### Evaluation Metrics (SVM Trained on 4,998 Samples)
- **Overall Accuracy**: **92.70%** (on test split of 1,000 records)
- **F1-Score Class Breakdown**:
  - `disgust`: 0.95
  - `fear`: 0.95
  - `surprise`: 0.93
  - `sad`: 0.92
  - `anger`: 0.91
  - `happy`: 0.90
