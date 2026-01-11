# app.py

import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load Assets
# -----------------------------
@st.cache_resource
def load_assets():
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    model = load_model("lstm_model_final.keras")

    return tokenizer, max_len, model


tokenizer, max_len, model = load_assets()

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Quote Generator", layout="centered")
st.title("📝 Quote Generator (LSTM)")
st.write("Generate complete sentences using your trained LSTM model.")

# -----------------------------
# User Inputs
# -----------------------------
seed_text = st.text_input("Enter starting text:", "life is")
num_words = st.number_input(
    "How many words to predict?",
    min_value=1,
    max_value=50,
    value=10
)

# -----------------------------
# Text Generation Function
# -----------------------------
def generate_sentence(seed_text, num_words):
    result = seed_text

    for _ in range(num_words):
        seq = tokenizer.texts_to_sequences([result])[0]
        seq = pad_sequences([seq], maxlen=max_len, padding="pre")

        prediction = model.predict(seq, verbose=0)
        predicted_index = np.argmax(prediction)

        # Convert index back to word
        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                result += " " + word
                break

    return result

# -----------------------------
# Generate Button
# -----------------------------
if st.button("Generate Sentence 🚀"):
    with st.spinner("Generating..."):
        generated_text = generate_sentence(seed_text.lower(), num_words)

    st.success("Generated Sentence:")
    st.write(generated_text)
