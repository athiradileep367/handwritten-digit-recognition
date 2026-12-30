import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Set random seeds
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# Create output folders
os.makedirs("model", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load MNIST dataset
(x_train_full, y_train_full), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

print("Dataset loaded successfully!")

# Normalize pixel values
x_train_full = x_train_full.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Split training data into training and validation
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full,
    y_train_full,
    test_size=5000,
    random_state=42,
    stratify=y_train_full
)

print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)
print("Testing images:", x_test.shape)

# --------------------------------
# BASELINE MODEL (MLP)
# --------------------------------

baseline_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

baseline_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining Baseline MLP...")

baseline_model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_data=(x_val, y_val)
)

baseline_loss, baseline_accuracy = baseline_model.evaluate(
    x_test, y_test, verbose=0
)

# --------------------------------
# CNN MODEL
# --------------------------------

x_train_cnn = x_train[..., np.newaxis]
x_val_cnn = x_val[..., np.newaxis]
x_test_cnn = x_test[..., np.newaxis]

cnn_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(10, activation="softmax")
])

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTraining CNN...")

history = cnn_model.fit(
    x_train_cnn,
    y_train,
    epochs=10,
    batch_size=128,
    validation_data=(x_val_cnn, y_val)
)

# --------------------------------
# MODEL EVALUATION
# --------------------------------

cnn_loss, cnn_accuracy = cnn_model.evaluate(
    x_test_cnn,
    y_test,
    verbose=0
)

print("\nMODEL COMPARISON")
print("-------------------------")
print(f"Baseline MLP Accuracy: {baseline_accuracy * 100:.2f}%")
print(f"CNN Accuracy: {cnn_accuracy * 100:.2f}%")

# Generate predictions
y_pred_prob = cnn_model.predict(x_test_cnn, verbose=0)
y_pred = np.argmax(y_pred_prob, axis=1)

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap="Blues")
plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.colorbar()

for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.savefig("results/confusion_matrix.png")
plt.close()

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("CNN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("results/accuracy.png")
plt.close()

# Loss graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("CNN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.savefig("results/loss.png")
plt.close()

# Save trained CNN
cnn_model.save("model/handwritten_digit_cnn.keras")

print("\nTraining completed!")
print("CNN model saved successfully!")
print("Results saved in the results folder.")
