import gradio as gr
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
import random
from PIL import Image

# Load your pre-trained model (replace with the actual model file path)
model = load_model('/Users/rohit12300/Desktop/cnn_model_scratch.h5')

# Mapping of class indices to folder names (corresponding to people's names)
class_folders = {
    0: 'Akshay Kumar',
    1: 'Alexandra Daddario',
    2: 'Alia Bhatt',
    3: 'Tom Cruise',
    4: 'rohit,  age-21,  Gender-male'
}  # Update this dictionary with actual class indices and folder names

# Base directory where the folders of people are located
base_directory = '/Users/rohit12300/Downloads/archive (7) 3/Original Images/Original Images/'


# Function to preprocess the image for model prediction
def preprocess_image(image):
    # Convert the image from PIL format to numpy array
    img = np.array(image)

    # Resize the image as per the model’s expected input size (e.g., 224x224)
    img_resized = cv2.resize(img, (224, 224))  # Resize according to model input size

    # Normalize the image
    img_array = img_resized / 255.0  # Normalization if required
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array


# Function to display a random image from the predicted person's folder
def display_random_image_from_folder(folder_path):
    image_files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    if image_files:
        random_image_file = random.choice(image_files)
        random_image_path = os.path.join(folder_path, random_image_file)

        # Load the random image
        random_img = Image.open(random_image_path).resize((200, 200))
        return random_img
    return None


# Function to recognize face using the pre-trained model
def recognize_face(image):
    preprocessed_img = preprocess_image(image)
    prediction = model.predict(preprocessed_img)

    # Debugging output
    print(f"Prediction: {prediction}, Shape: {prediction.shape}")

    predicted_class = np.argmax(prediction)
    print(f"Predicted Class Index: {predicted_class}")

    predicted_folder_name = class_folders.get(predicted_class, "Unknown")
    folder_path = os.path.join(base_directory, predicted_folder_name)

    print(f"Checking folder path: {folder_path}")
    if os.path.exists(folder_path):
        random_img = display_random_image_from_folder(folder_path)
        return predicted_folder_name, random_img
    return "Folder not found", None


# Create Gradio interface
iface = gr.Interface(
    fn=recognize_face,
    inputs=gr.Image(type="pil"),  # Updated way to define input type
    outputs=[gr.Textbox(label="Recognized Face"), gr.Image(label="Random Image from Folder")],
    title="Facial Recognition System",
    description="Upload an image to recognize a face and see a random image from the corresponding folder."
)

# Launch the interface
iface.launch()
