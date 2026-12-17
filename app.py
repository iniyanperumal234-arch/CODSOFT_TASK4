from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_model.joblib"

st.set_page_config(page_title="Spam SMS Detector", page_icon="📩", layout="centered")
st.title("📩 Spam SMS Detection")
st.write("Enter a text message to check whether it looks like spam or a genuine message.")
if not MODEL_PATH.exists():
    st.warning("Model not found. First run: python train.py")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
message = st.text_area("SMS message", placeholder="Type or paste your message here...")
if st.button("Check message", type="primary"):
    if not message.strip():
        st.error("Please enter a message.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        labels = list(model.classes_)
        confidence = float(probabilities[labels.index(prediction)])
        if prediction == "spam":
            st.error(f"Prediction: SPAM ({confidence:.1%} model confidence)")
        else:
            st.success(f"Prediction: HAM / GENUINE ({confidence:.1%} model confidence)")
        st.caption("This is a machine-learning estimate, not a guarantee. Avoid opening suspicious links.")
