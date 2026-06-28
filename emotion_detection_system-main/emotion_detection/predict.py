import os
import sys
import joblib
from preprocessing import preprocess_text

# Reconfigure console encoding for Unicode support
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stdin, 'reconfigure'):
    sys.stdin.reconfigure(encoding='utf-8')

def load_pipeline():
    model_path = "models/emotion_model.pkl"
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please run train.py first.")
        sys.exit(1)
    
    pipeline = joblib.load(model_path)
    return pipeline['vectorizer'], pipeline['model']

def predict_emotion(text, vectorizer, model):
    # Preprocess
    clean = preprocess_text(text)
    if not clean:
        return "neutral/unknown", 0.0
        
    # Transform
    vec = vectorizer.transform([clean])
    
    # Predict
    pred_label = model.predict(vec)[0]
    
    # Get probabilities
    probs = model.predict_proba(vec)[0]
    classes = model.classes_
    class_prob = dict(zip(classes, probs))
    confidence = class_prob.get(pred_label, 0.0)
    
    return pred_label, confidence

def main():
    vectorizer, model = load_pipeline()
    
    if len(sys.argv) > 1:
        # Predict from CLI argument
        text = " ".join(sys.argv[1:])
        label, confidence = predict_emotion(text, vectorizer, model)
        print(f"\nInput Text: {text}")
        print(f"Predicted Emotion: {label.upper()} ({confidence * 100:.2f}% confidence)")
    else:
        # Interactive mode
        print("=== Gujarati Text Emotion Predictor ===")
        print("Enter a Gujarati sentence to predict its emotion. Type 'exit' to quit.\n")
        while True:
            try:
                text = input("Gujarati Text > ").strip()
                if text.lower() == 'exit':
                    break
                if not text:
                    continue
                
                label, confidence = predict_emotion(text, vectorizer, model)
                print(f"Emotion: {label.upper()} (Confidence: {confidence * 100:.2f}%)\n")
            except (KeyboardInterrupt, EOFError):
                break

if __name__ == "__main__":
    main()
