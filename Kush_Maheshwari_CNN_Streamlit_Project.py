"""
MINOR PROJECT: CNN IMAGE CLASSIFICATION AND STREAMLIT APPLICATION
Student: Kush Maheshwari
Dataset: MNIST handwritten digits (0 to 9)

This single Python file contains:
PART A - CNN model training, evaluation, sample predictions and plots.
PART B - Streamlit application to upload a handwritten digit image and
          predict the digit using the trained CNN.

Install requirements:
    pip install tensorflow streamlit pillow matplotlib numpy

Run Part A (train and evaluate):
    python Kush_Maheshwari_CNN_Streamlit_Project.py

Run Part B (web application):
    streamlit run Kush_Maheshwari_CNN_Streamlit_Project.py

The trained model and generated plots are created locally when the program
runs. Do not submit those extra files unless your teacher asks for them.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

MODEL_FILE = "mnist_cnn_model.keras"
PLOT_DIR = "cnn_project_outputs"


# ============================================================
# PART A - CNN IMAGE CLASSIFICATION USING MNIST
# ============================================================

def load_and_preprocess_data():
    """Load MNIST and scale image pixels from 0-255 to 0-1."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # CNN expects image dimensions: height, width, channels.
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    print("Training images:", x_train.shape)
    print("Testing images:", x_test.shape)
    print("Classes:", list(range(10)))
    return (x_train, y_train), (x_test, y_test)


def build_cnn_model():
    """Create a small beginner-friendly convolutional neural network."""
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def save_training_plots(history, x_test, y_test, predictions):
    """Save accuracy, loss and sample prediction charts."""
    os.makedirs(PLOT_DIR, exist_ok=True)

    # Training and validation accuracy
    plt.figure(figsize=(7, 4))
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "accuracy.png"))
    plt.close()

    # Training and validation loss
    plt.figure(figsize=(7, 4))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "loss.png"))
    plt.close()

    # Sample actual and predicted labels
    plt.figure(figsize=(10, 5))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[i].squeeze(), cmap="gray")
        plt.title(f"Actual: {y_test[i]}\\nPredicted: {predictions[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "sample_predictions.png"))
    plt.close()


def train_and_evaluate():
    """Train the CNN, evaluate test data and show correct/incorrect examples."""
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()

    model = build_cnn_model()
    print("\\nMODEL SUMMARY")
    model.summary()

    # A small validation split is taken from the training data.
    history = model.fit(
        x_train, y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\\nTest accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")

    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    correct_indices = np.where(predictions == y_test)[0]
    incorrect_indices = np.where(predictions != y_test)[0]

    print("\\nCorrect predictions:", len(correct_indices))
    print("Incorrect predictions:", len(incorrect_indices))
    print("\\nFirst 10 actual labels:   ", y_test[:10])
    print("First 10 predicted labels:", predictions[:10])

    save_training_plots(history, x_test, y_test, predictions)

    # Save model locally for the Streamlit application.
    model.save(MODEL_FILE)
    print(f"\\nModel saved locally as: {MODEL_FILE}")
    print(f"Charts saved in folder: {PLOT_DIR}")

    # Display one correct and one incorrect prediction if available.
    if len(correct_indices) > 0:
        idx = correct_indices[0]
        print(f"Example correct prediction: actual={y_test[idx]}, predicted={predictions[idx]}")
    if len(incorrect_indices) > 0:
        idx = incorrect_indices[0]
        print(f"Example incorrect prediction: actual={y_test[idx]}, predicted={predictions[idx]}")

    return model


# ============================================================
# PART B - STREAMLIT APPLICATION
# ============================================================

def run_streamlit_app():
    """Launch a simple web app for handwritten digit image prediction."""
    import streamlit as st
    from PIL import Image, ImageOps

    st.set_page_config(page_title="Handwritten Digit Classifier", page_icon="🔢")
    st.title("Handwritten Digit Recognition")
    st.write(
        "Upload an image of one handwritten digit (0–9). "
        "The CNN model will predict which digit is shown."
    )
    st.info(
        "For best results, upload a clear image with one dark digit on a "
        "light background. The app converts it to a 28 × 28 grayscale image."
    )

    @st.cache_resource
    def get_model():
        if os.path.exists(MODEL_FILE):
            return tf.keras.models.load_model(MODEL_FILE)
        st.warning("No saved model found. Training the CNN for the first time. Please wait.")
        (x_train, y_train), _ = load_and_preprocess_data()
        cnn = build_cnn_model()
        cnn.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1, verbose=0)
        cnn.save(MODEL_FILE)
        return cnn

    uploaded_file = st.file_uploader(
        "Choose a digit image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("L")
            st.image(image, caption="Uploaded image", width=220)

            # Prepare image for MNIST-like model input.
            image = ImageOps.fit(image, (28, 28))
            image_array = np.array(image).astype("float32") / 255.0

            # MNIST digits are bright on a dark background.
            # Invert automatically when the uploaded background is bright.
            if image_array.mean() > 0.5:
                image_array = 1.0 - image_array

            image_array = image_array.reshape(1, 28, 28, 1)

            if st.button("Predict Digit"):
                cnn = get_model()
                probabilities = cnn.predict(image_array, verbose=0)[0]
                predicted_digit = int(np.argmax(probabilities))
                confidence = float(np.max(probabilities)) * 100

                st.success(f"Predicted digit: {predicted_digit}")
                st.write(f"Model confidence: {confidence:.2f}%")

                st.subheader("Prediction probabilities")
                probability_table = {
                    "Digit": list(range(10)),
                    "Probability (%)": [round(float(p) * 100, 2) for p in probabilities]
                }
                st.bar_chart(
                    {str(i): float(probabilities[i]) for i in range(10)}
                )
                st.dataframe(probability_table, use_container_width=True)

        except Exception as error:
            st.error(f"Could not process this image. Please upload a valid image. Details: {error}")

    st.caption("Project by Kush Maheshwari | CNN trained on the MNIST dataset")


if __name__ == "__main__":
    # Streamlit sets this environment variable when the app is launched.
    if os.environ.get("STREAMLIT_SERVER_RUNNING") == "true" or "streamlit" in sys.argv[0].lower():
        run_streamlit_app()
    elif len(sys.argv) > 1 and sys.argv[1] == "app":
        run_streamlit_app()
    else:
        train_and_evaluate()
