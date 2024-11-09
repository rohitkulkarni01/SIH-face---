import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import shuffle

# Path to dataset
dataset_path = 'archive (7) 2/Original Images/Original Images/'

# Hyperparameters
img_size = (160, 160)  # Image size expected by the CNN
batch_size = 32
epochs = 20

# Preprocess the dataset
def load_images_and_labels(dataset_path, img_size):
    images = []
    labels = []
    for person in os.listdir(dataset_path):
        person_folder = os.path.join(dataset_path, person)
        if not os.path.isdir(person_folder):
            continue
        for img_name in os.listdir(person_folder):
            img_path = os.path.join(person_folder, img_name)
            img = tf.keras.preprocessing.image.load_img(img_path, target_size=img_size)
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            images.append(img_array)
            labels.append(person)
    images = np.array(images, dtype='float32') / 255.0  # Normalize images
    labels = np.array(labels)
    return images, labels

# Load the dataset
images, labels = load_images_and_labels(dataset_path, img_size)

# Encode labels
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels)

# Shuffle and split the data into training and validation sets
images, labels = shuffle(images, labels)
X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42)

# Data Augmentation
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
)

val_datagen = ImageDataGenerator()

# Build a simple CNN model
def build_model(input_shape):
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dense(len(np.unique(labels)), activation='softmax'))  # Output layer
    return model

# Compile the model
input_shape = (img_size[0], img_size[1], 3)
model = build_model(input_shape)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the model
train_generator = train_datagen.flow(X_train, y_train, batch_size=batch_size)
val_generator = val_datagen.flow(X_val, y_val, batch_size=batch_size)

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    verbose=1
)

# Save the trained model
model.save('face_recognition_model.h5')

# Function to recognize a new face
def recognize_face(model, new_image_path, label_encoder, img_size):
    img = tf.keras.preprocessing.image.load_img(new_image_path, target_size=img_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    predicted_label = np.argmax(predictions)
    predicted_person = label_encoder.inverse_transform([predicted_label])
    print(f"Predicted person: {predicted_person[0]}")

# Example usage with a new image
new_image_path = 'archive (7) 2/Original Images/Original Images/bill gates, age 60/img1.jpeg'
recognize_face(model, new_image_path, label_encoder, img_size)
