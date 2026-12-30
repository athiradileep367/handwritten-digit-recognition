# Handwritten Digit Recognition Using Deep Learning

## 1. Project Overview

This project uses a Convolutional Neural Network (CNN) to recognize handwritten digits from 0 to 9.

The model is trained using the MNIST dataset, which contains grayscale handwritten digit images of size 28 × 28 pixels.

A Streamlit web application allows users to upload an image and receive a predicted digit.

## 2. Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Pillow
- Google Colab
- GitHub

## 3. Model Architecture

The project uses a CNN with:

- Two convolutional layers
- Two max-pooling layers
- Flatten layer
- Dense layer with 128 neurons
- Dropout layer
- Softmax output layer with 10 classes

A simple Multilayer Perceptron (MLP) is also trained as a baseline for comparison.

## 4. Dataset

Dataset: MNIST Handwritten Digits

- Training images: 55,000
- Validation images: 5,000
- Testing images: 10,000
- Image dimensions: 28 × 28
- Number of classes: 10 (digits 0–9)

The original MNIST training partition was divided into training and validation sets. The separate MNIST test partition was reserved for final evaluation.

## 5. Results

CNN Test Accuracy: 99.12%

Macro Precision: 99.12%

Macro Recall: 99.11%

Macro F1-score: 99.11%

The CNN achieved strong performance on the MNIST test dataset.

## 6. Installation

Clone the repository:

```bash
git clone https://github.com/athiradileep367/handwritten-digit-recognition.git
cd handwritten-digit-recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 7. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

Upload a handwritten digit image to receive a prediction.

## 8. Project Structure

```text
handwritten-digit-recognition/
│
├── model/
│   ├── README.md
│   └── handwritten_digit_cnn.keras
│
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## 9. Limitations

- The model is trained on the MNIST dataset.
- It may not perform equally well on photographs or unusual handwriting.
- Image quality, background and digit positioning can affect predictions.
- The confidence score is not a guarantee of correctness.

## 10. AI Tool Usage

AI assistance was used for learning, understanding code, debugging and improving project documentation. Model development, training and evaluation were performed using Python and TensorFlow in Google Colab.
