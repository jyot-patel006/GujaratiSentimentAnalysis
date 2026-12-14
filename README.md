# Gujarati Sentiment Analysis: Emotion Detection from Text

A machine learning project that classifies **Gujarati text** into six emotions:

| 😊 Happy | 😢 Sad | 😠 Anger | 😨 Fear | 😲 Surprise | 🤢 Disgust |
|---------|-------|---------|--------|------------|-----------|

It includes a full pipeline: dataset cleaning, dataset expansion, Gujarati text preprocessing, TF-IDF features, an SVM classifier, a command-line predictor and an interactive **Streamlit** web app.

---

## ✨ Features

- **Gujarati-specific preprocessing**: keeps only Gujarati script (Unicode `U+0A80` to `U+0AFF`) and removes a custom list of Gujarati stopwords
- **Balanced dataset**: 4,998 sentences, 833 per emotion
- **TF-IDF + linear SVM** model with unigram and bigram features
- **CLI predictor** with confidence scores, run with an argument or interactively
- **Streamlit web app** with:
  - a text box for any Gujarati sentence
  - one-click sample sentences for each emotion
  - a color-coded result card
  - a **preprocessing visualizer** that shows raw, normalized and stopword-free text
- **Confusion matrix** script for evaluating the model

---

## 🧠 How It Works

```text
Gujarati text
   │
   ▼
Normalization   → keep only Gujarati characters, collapse whitespace
   │
   ▼
Tokenization    → split into words
   │
   ▼
Stopword removal → drop common words such as છે, અને, તો, પણ, જ
   │
   ▼
TF-IDF          → up to 5,000 features, unigrams + bigrams
   │
   ▼
Linear SVM      → class_weight="balanced", probability estimates on
   │
   ▼
Predicted emotion + confidence
```

---

## 📂 Repository Structure

```text
GujaratiSentimentAnalysis/
└── emotion_detection/
    ├── dataset.csv                          # Raw source data (Gujarati subset of an emotional speech dataset)
    ├── dataset/
    │   ├── gujarati_emotion_dataset.csv     # Cleaned text/emotion dataset
    │   └── gujarati_emotion_dataset_5000.csv # Expanded, balanced dataset used for training
    ├── models/
    │   └── emotion_model.pkl                # Trained TF-IDF vectorizer + SVM (joblib)
    ├── preprocessing.py                     # Normalization, tokenization, stopword removal
    ├── clean_dataset.py                     # Raw data → text/emotion CSV
    ├── expand_dataset.py                    # Template-based expansion to 833 sentences per class
    ├── train.py                             # Trains and evaluates the model, saves the .pkl
    ├── predict.py                           # Command-line predictor
    ├── generate_confusion_matrix.py         # Builds confusion_matrix.png
    ├── confusion_matrix.csv / .png          # Evaluation results
    ├── app.py                               # Streamlit web app
    ├── requirements.txt
    └── README.md                            # Detailed project documentation
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or later

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/jyot-patel006/GujaratiSentimentAnalysis.git
cd GujaratiSentimentAnalysis/emotion_detection

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

> Run every command below from inside the `emotion_detection/` folder, because the scripts use relative paths.

### 2. Run the web app

A trained model is already included, so you can start the app right away:

```bash
streamlit run app.py
```

### 3. Predict from the command line

```bash
# Single sentence
python predict.py "હું આજે બહુ જ ખુશ છું!"

# Interactive mode (type 'exit' to quit)
python predict.py
```

Example output:

```text
Input Text: હું આજે બહુ જ ખુશ છું!
Predicted Emotion: HAPPY (xx.xx% confidence)
```

---

## 🔁 Rebuilding the Pipeline from Scratch

| Step | Command | What it does |
|------|---------|--------------|
| 1 | `python clean_dataset.py` | Reads `dataset.csv`, drops the audio columns, renames `style` to `emotion`, lowercases labels and removes nulls, blanks and duplicates |
| 2 | `python expand_dataset.py` | Generates grammatically consistent sentences from per-emotion templates (subject + event + feeling) to reach 833 unique sentences per class |
| 3 | `python train.py` | Preprocesses text, makes a stratified 80/20 split, trains the SVM, prints accuracy and a classification report, and saves `models/emotion_model.pkl` |
| 4 | `python generate_confusion_matrix.py` | Plots the confusion matrix on the test split and saves `confusion_matrix.png` |

> Step 4 also needs `matplotlib` and `seaborn`: `pip install matplotlib seaborn`

---

## 📊 Results

Test set: 1,000 sentences (20% stratified split of the 4,998-sentence dataset).

Confusion matrix from `confusion_matrix.csv` (rows are true labels, columns are predictions):

|              | anger | disgust | fear | happy | sad | surprise |
|--------------|:-----:|:-------:|:----:|:-----:|:---:|:--------:|
| **anger**    | 165 | 0 | 0 | 0 | 0 | 1 |
| **disgust**  | 1 | 165 | 0 | 0 | 0 | 0 |
| **fear**     | 0 | 0 | 167 | 0 | 0 | 0 |
| **happy**    | 0 | 0 | 0 | 167 | 0 | 0 |
| **sad**      | 0 | 0 | 0 | 1 | 166 | 0 |
| **surprise** | 0 | 1 | 0 | 1 | 0 | 165 |

![Confusion Matrix](emotion_detection/confusion_matrix.png)

---

## ⚠️ Limitations

- Most of the training data is **generated from templates**, so the test set is very similar to the training set. Accuracy on real-world Gujarati text (social media, reviews, news) will likely be lower.
- The preprocessing step **removes all non-Gujarati characters**, so English words, emojis and numbers in mixed-language text are ignored.
- There is no **neutral** class. Every input is assigned one of the six emotions, and an input that is empty after preprocessing returns `neutral/unknown` in the CLI.

## 🔮 Future Improvements

- Train on more real, human-written Gujarati text
- Try transformer models such as IndicBERT or MuRIL
- Add a neutral class and support for mixed Gujarati and English text

---

## 🛠️ Tech Stack

Python · pandas · NumPy · scikit-learn · joblib · Streamlit · matplotlib · seaborn

## 👤 Author

**Jyot Patel**: [@jyot-patel006](https://github.com/jyot-patel006)
