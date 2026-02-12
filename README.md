# Story Generation using LSTM & GRU

## Project Overview
This project demonstrates the use of advanced Natural Language Processing (NLP) techniques to generate stories automatically. By leveraging LSTM (Long Short-Term Memory) and GRU (Gated Recurrent Unit) models, the system can create coherent and contextually relevant narratives. The project is implemented in Python and utilizes popular libraries such as Keras, Scikit-learn, NumPy, and Gensim.

## Features
- **Two Models**: Both LSTM and GRU models are implemented for story generation.
- **Interactive Prediction**: Users can input seed words and context to generate stories interactively.
- **Customizable Training**: The training process is configurable, allowing adjustments to sequence length, context vectors, and more.
- **Human Evaluation**: The model achieves 79% accuracy based on human evaluation.

## Dataset
The dataset used for training is sourced from a collection of classic short stories. You can access the dataset [here](http://www.classicshorts.com/bib.html). The data is preprocessed to remove punctuation and filter sentences with fewer than 7 words.

## Methodology
1. **Data Preprocessing**: Sentences are cleaned, tokenized, and vectorized using one-hot encoding.
2. **Model Architecture**: 
   - Bidirectional LSTM with 256 hidden units.
   - GRU model for comparison.
   - "ReLU" activation in hidden layers and "Softmax" for output.
3. **Training**: Limited to 100,000 instances to optimize memory usage.
4. **Prediction**: Generates text iteratively based on user-provided seed words.

## How to Run
### Prerequisites
Ensure you have the following installed:
- Python 3.8 or higher
- pip (Python package manager)

### Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/Story-Generation-using-LSTM-and-GRU.git
   cd Story-Generation-using-LSTM-and-GRU
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Dataset Setup
1. Download the dataset from [here](http://www.classicshorts.com/bib.html).
2. Place the dataset in the `data/` directory (create the directory if it doesn't exist).

### Training the Models
1. Open the respective Jupyter Notebook:
   - For GRU: `GRU_Automatic_Story_Generation.ipynb`
   - For LSTM: `LSTM_Automatic_Story_Generation.ipynb`
2. Run all cells to preprocess the data, train the model, and save the trained weights.

### Generating Stories
1. Use the trained models to generate stories interactively:
   - Run the `app.py` script:
     ```bash
     python app.py
     ```
   - Provide seed words and context when prompted.
2. Alternatively, use the notebooks to generate stories by running the prediction cells.

## Dependencies
- Python
- Keras
- Scikit-learn
- NumPy
- Gensim

## Folder Structure
```
Story-Generation-using-LSTM-and-GRU-main/
├── app.py
├── GRU_Automatic_Story_Generation.ipynb
├── LSTM_Automatic_Story_Generation.ipynb
├── README.md
├── temp.py
├── templates/
│   └── index.html
├── tokenizers/
├── Trained Models/
│   ├── GRU.h5
│   └── LSTM.h5
```

## Future Work
- Extend the system to generate news articles, jokes, or social media posts.
- Improve contextual understanding by incorporating semantic analysis and synonym handling.

## License
This project is licensed under the MIT License. Feel free to use, modify, and distribute it as per the license terms.

---
Happy Story Generation!
