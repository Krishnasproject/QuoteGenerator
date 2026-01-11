# 📝 Quote Generator (LSTM)

This project is a web application that generates complete sentences and quotes using a trained Long Short-Term Memory (LSTM) model. You can provide a starting text (seed), and the model will predict the next words to complete the sentence.

## ✨ Features

*   **Text Generation:** Completes sentences based on a given seed text.
*   **Customizable Length:** Specify the number of words to generate.
*   **Web Interface:** Easy-to-use interface built with Streamlit.
*   **Pre-trained Model:** Uses a pre-trained LSTM model for quote generation.

## 🧠 How it Works

The core of this project is a character-level LSTM model trained on a dataset of quotes (`qoute_dataset.csv`). The model learns the patterns and relationships between words in the training data. When you provide a seed text, the model predicts the most likely next word, then appends it to the input and repeats the process to generate a sequence of words.

## 🚀 Getting Started

Follow these instructions to get a copy of the project up and running on your local machine.

### Prerequisites

You need to have Python installed on your system.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd <repository-directory>
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the dependencies:**
    Since there is no `requirements.txt` file, you can install the necessary libraries using pip:
    ```bash
    pip install streamlit numpy tensorflow
    ```

### Running the Application

1.  **Start the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

2.  Open your web browser and navigate to the URL provided by Streamlit (usually `http://localhost:8501`).

## Usage

1.  Enter the beginning of a sentence or a few words in the "Enter starting text" input field.
2.  Choose the number of words you want the model to predict.
3.  Click the "Generate Sentence 🚀" button.
4.  The generated sentence will appear below.

## 📂 Files in the Repository

*   `app.py`: The main Python script that runs the Streamlit web application.
*   `lstm_model_final.keras`: The pre-trained Keras LSTM model for text generation.
*   `tokenizer.pkl`: A pickled tokenizer object used to convert text to sequences of integers.
*   `max_len.pkl`: A pickled integer representing the maximum sequence length the model was trained on.
*   `qoute_dataset.csv`: The dataset of quotes used to train the LSTM model.
