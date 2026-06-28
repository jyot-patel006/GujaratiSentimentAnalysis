import os
import streamlit as st
import pandas as pd
import joblib
from preprocessing import preprocess_text, clean_text

# Set page config
st.set_page_config(
    page_title="Gujarati Emotion Detection",
    page_icon="📖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom Styling to hide headers, deploy buttons, and toolbars completely
st.markdown("""
    <style>
    /* Hide Deploy Button and Header Toolbar */
    [data-testid="stToolbar"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        visibility: hidden !important;
        height: 0px !important;
    }
    div[data-testid="stDecoration"] {
        display: none !important;
    }
    .stDeployButton {
        display: none !important;
    }
    
    /* Hide hamburger menu if visible */
    #MainMenu {
        visibility: hidden !important;
    }
    
    /* Result card styling */
    .emotion-card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        color: white;
        font-weight: bold;
        font-size: 1.8rem;
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to load model
@st.cache_resource
def load_model():
    model_path = "models/emotion_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

def find_dataset_and_columns():
    """
    Automatically detects the correct dataset file in the workspace
    and identifies the text and emotion column names.
    """
    preferred_paths = [
        "dataset/gujarati_emotion_dataset_5000.csv",
        "dataset/gujarati_emotion_dataset.csv",
        "dataset.csv",
        "clean_dataset.csv",
        "train.csv"
    ]
    
    # Check preferred paths first
    all_csvs = [p for p in preferred_paths if os.path.exists(p)]
            
    # Search root and subdirectories (excluding virtual environments and system folders)
    for root, dirs, files in os.walk("."):
        if any(ignored in root for ignored in ["venv", ".git", "__pycache__"]):
            continue
        for file in files:
            if file.endswith(".csv"):
                full_path = os.path.join(root, file).replace("\\", "/")
                if full_path not in all_csvs:
                    all_csvs.append(full_path)
                    
    # Read headers to find columns matching text and emotion
    for csv_path in all_csvs:
        try:
            df_head = pd.read_csv(csv_path, nrows=5)
            cols = [c.lower() for c in df_head.columns]
            
            emotion_col = None
            for ec in ['emotion', 'style', 'label', 'class']:
                if ec in cols:
                    emotion_col = df_head.columns[cols.index(ec)]
                    break
            
            text_col = None
            for tc in ['text', 'sentence', 'clean_text']:
                if tc in cols:
                    text_col = df_head.columns[cols.index(tc)]
                    break
                    
            if emotion_col and text_col:
                return csv_path, text_col, emotion_col
        except Exception:
            continue
            
    return None, None, None

@st.cache_data
def load_dataset(csv_path):
    """Loads and caches the dataset."""
    if csv_path and os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

# Load model
model_data = load_model()

# Initialize session state for text input value
if 'user_input' not in st.session_state:
    st.session_state.user_input = ""

def set_sample(emotion):
    """Callback to load dataset, filter by class, select a random sentence, and update input state."""
    csv_path, text_col, emotion_col = find_dataset_and_columns()
    if not csv_path:
        st.error("No valid dataset CSV file could be detected in the workspace.")
        return
        
    df = load_dataset(csv_path)
    if df is not None:
        # Case-insensitive class filtering
        samples_df = df[df[emotion_col].astype(str).str.lower() == emotion.lower()]
        if not samples_df.empty:
            random_sentence = samples_df.sample(1)[text_col].iloc[0]
            st.session_state.user_input = random_sentence
        else:
            st.warning(f"No records found in the dataset for emotion class: {emotion}")
    else:
        st.error(f"Failed to load dataset from path: {csv_path}")

# Main Layout
st.title("🔮 Predict Text Emotion")

# Text Input widget synced with session state 'user_input'
user_input = st.text_area(
    "Enter Gujarati text here:", 
    height=120, 
    placeholder="દા.ત. હું ખૂબ જ ખુશ છું આજે!", 
    key="user_input"
)

# Predefined sample buttons
st.markdown("**Or try these sample sentences:**")
samples = ["Happy", "Sad", "Anger", "Fear", "Surprise", "Disgust"]

cols = st.columns(3)
for idx, label in enumerate(samples):
    with cols[idx % 3]:
        st.button(f"{label.upper()} Sample", key=f"btn_{idx}", on_click=set_sample, args=(label,))

if st.button("🚀 Analyze Emotion", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some Gujarati text to analyze.")
    elif model_data is None:
        st.error("Model file `models/emotion_model.pkl` not found. Please train the model first.")
    else:
        # Preprocessing
        cleaned_text = preprocess_text(user_input)
        
        # Predict
        vectorizer = model_data['vectorizer']
        clf = model_data['model']
        
        vec_input = vectorizer.transform([cleaned_text])
        prediction = clf.predict(vec_input)[0]
        
        # Color maps for emotions
        color_map = {
            'happy': '#10B981',      # Green
            'sad': '#3B82F6',        # Blue
            'anger': '#EF4444',      # Red
            'fear': '#8B5CF6',       # Purple
            'surprise': '#F59E0B',   # Orange
            'disgust': '#6B7280'     # Gray
        }
        
        emotion_emoji = {
            'happy': '😊 HAPPY',
            'sad': '😢 SAD',
            'anger': '😠 ANGER',
            'fear': '😨 FEAR',
            'surprise': '😲 SURPRISE',
            'disgust': '🤢 DISGUST'
        }
        
        st.markdown("### Result:")
        selected_color = color_map.get(prediction, '#333')
        emoji_label = emotion_emoji.get(prediction, prediction.upper())
        
        st.markdown(
            f'<div class="emotion-card" style="background-color: {selected_color}">{emoji_label}</div>',
            unsafe_allow_html=True
        )

st.divider()

# Preprocessing visualizer
st.subheader("🛠️ Text Preprocessing Visualizer")
sample_prep_text = st.text_input("Test preprocessing on any sentence:", value="ખૂબ જ સુંદર ચિત્ર છે!")
if sample_prep_text:
    st.write(f"1. **Raw Text:** `{sample_prep_text}`")
    st.write(f"2. **Normalized Text:** `{clean_text(sample_prep_text)}`")
    st.write(f"3. **Preprocessed Text (Stopwords Removed):** `{preprocess_text(sample_prep_text)}`")
