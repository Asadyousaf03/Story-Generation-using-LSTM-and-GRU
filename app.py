from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle
import os

# Initialize Flask app
app = Flask(__name__)

# Enable CORS for all routes
CORS(app)

# Load GRU and LSTM models
gru_model = load_model('Notebooks/GRU.h5', compile=False)
lstm_model = load_model('Notebooks/LSTM.h5', compile=False)  # Uncomment for LSTM when needed

# Load tokenizer and set sequence length
with open('Notebooks/lstm_tokenizer.pkl', 'rb') as file:
    tokenizer = pickle.load(file)
seq_length = 50  # Set sequence length

# Serve the HTML file on root route
@app.route('/')
def serve_html():
    return send_from_directory(os.getcwd(), 'templates/index.html')  # Assuming the HTML file is in the same directory as this script

def generate_story(model, tokenizer, seq_length, seed_text, n_words):
    """
    Generate a story using the given model, tokenizer, and seed text.
    """
    text = []
    for _ in range(n_words):
        encoded = tokenizer.texts_to_sequences([seed_text])[0]
        encoded = pad_sequences([encoded], maxlen=seq_length, padding='pre')
        pred = model.predict(encoded, verbose=0)  # Add verbose=0 to suppress logs
        y_pred = np.argmax(pred, axis=1)
        predicted_word = ''
        for word, index in tokenizer.word_index.items():
            if index == y_pred:
                predicted_word = word
                break
        if predicted_word == '':  # If no prediction is found, stop the loop
            break
        seed_text += ' ' + predicted_word
        text.append(predicted_word)
    return ' '.join(text)

@app.route('/generate', methods=['POST'])
def generate():
    """
    API endpoint to generate stories based on GRU (and optionally LSTM).
    """
    data = request.json
    prompt = data.get('prompt', '')
    n_words = data.get('n_words', 50)

    if not prompt:
        return jsonify({'error': 'Prompt is required'}), 400

    gru_story = generate_story(gru_model, tokenizer, seq_length, prompt, n_words)
    lstm_story = generate_story(lstm_model, tokenizer, seq_length, prompt, n_words)

    return jsonify({'gru': gru_story, 'lstm': lstm_story})

@app.route('/example-prompts', methods=['GET'])
def example_prompts():
    """
    API endpoint to fetch example prompts for the user.
    """
    prompts = [
        "Once upon a time in a futuristic world...",
        "In the heart of a dense forest...",
        "A brave knight set out on a quest...",
    ]
    return jsonify({'prompts': prompts})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)  # Ensure server runs on the correct host and port
