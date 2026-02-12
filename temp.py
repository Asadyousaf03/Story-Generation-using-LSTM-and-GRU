import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle



# Load models
gru_model = load_model(r'C:\Users\Asadullah Yousaf\Downloads\Story-Generation-using-LSTM-and-GRU-main\Story-Generation-using-LSTM-and-GRU-main\my_streamlit_app\GRU.h5')
lstm_model = load_model(r'C:\Users\Asadullah Yousaf\Downloads\Story-Generation-using-LSTM-and-GRU-main\Story-Generation-using-LSTM-and-GRU-main\my_streamlit_app\LSTM.h5')


# Load tokenizer and sequence length
with open('tokenizers/lstm_tokenizer.pkl', 'rb') as file:
    tokenizer = pickle.load(file)
seq_length = 50  # Assuming sequence length is 50 from the scripts

def generate_story(model, tokenizer, seq_length, seed_text, n_words):
    text = []
    for _ in range(n_words):
        encoded = tokenizer.texts_to_sequences([seed_text])[0]
        encoded = pad_sequences([encoded], maxlen=seq_length, padding='pre')
        pred = model.predict(encoded)
        y_pred = np.argmax(pred, axis=1)
        predicted_word = ''
        for word, index in tokenizer.word_index.items():
            if index == y_pred:
                predicted_word = word
                break
        seed_text += ' ' + predicted_word
        text.append(predicted_word)
    return ' '.join(text)

# Streamlit App
st.title("Story Generator using GRU and LSTM Models")

# Prompt input
prompt = st.text_input("Enter a seed text (prompt):", "Once upon a time in a futuristic world...")

# Number of words to generate
n_words = st.number_input("Number of words to generate:", min_value=1, max_value=500, value=50)

# Generate stories button
if st.button("Generate Story"):
    if not prompt.strip():
        st.error("Prompt is required to generate a story.")
    else:
        with st.spinner("Generating stories..."):
            gru_story = generate_story(gru_model, tokenizer, seq_length, prompt, n_words)
            lstm_story = generate_story(lstm_model, tokenizer, seq_length, prompt, n_words)
        st.subheader("Generated Story using GRU:")
        st.write(gru_story)

        st.subheader("Generated Story using LSTM:")
        st.write(lstm_story)

# Example prompts
st.sidebar.title("Example Prompts")
st.sidebar.write(
    "Here are some example prompts you can use:")
st.sidebar.markdown(
    "- Once upon a time in a futuristic world...\n" 
    "- In the heart of a dense forest...\n" 
    "- A brave knight set out on a quest..."
)
