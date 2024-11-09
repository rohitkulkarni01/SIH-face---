from flask import Flask, request, jsonify, render_template, url_for
import os
from werkzeug.utils import secure_filename
from keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the pre-trained model
model = load_model('my_model_final.h5')  # Ensure this path is correct

# Define classes (ensure this matches your actual class names)
classes = ['Akshay Kumar', 'Alexandra Daddario', 'Alia Bhatt,age 34, Gender-Femail', 'Amitabh Bachchan',
           'Andy Samberg', 'Anushka Sharma', 'bill gates, age 60', 'Billie Eilish', 'Brad Pitt', 'Camila Cabello',
           'Charlize Theron', 'Claire Holt', 'Courtney Cox', 'Dwayne Johnson', 'Elizabeth Olsen', 'Ellen Degeneres',
           'Henry Cavill', 'Hrithik Roshan', 'Hugh Jackman', 'jeff bezoz, age 61', 'Jessica Alba', 'Kashyap',
           'Lisa Kudrow', 'Margot Robbie', 'mark, age 35', 'Marmik', 'Natalie Portman', 'Priyanka Chopra',
           'Robert Downey Jr', 'Roger Federer', 'Tom Cruise', 'Vijay Deverakonda', 'Virat Kohli',
           'Zac Efron','rohit,  age-21,  Gender-male']

# Set upload folder and allowed extensions
UPLOAD_FOLDER = 'static/uploads/'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit file size to 16MB

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg'}

# Route for homepage
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/criminal_detection')
def criminal_detection():
    return render_template('criminal_detection.html')

@app.route('/missing_people')
def missing_people():
    return render_template('missing_people.html')

@app.route('/both')
def both():
    return render_template('both.html')

# Route for predicting uploaded image
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400  # Return error with status 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400  # Return error with status 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Process the uploaded image
        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        # Predict the class using the pre-trained model
        prediction = model.predict(img_array)
        predicted_class = classes[np.argmax(prediction)]

        # Return the image path and prediction result
        return jsonify({
            'image': url_for('static', filename=f'uploads/{filename}'),
            'prediction': predicted_class
        })
    else:
        return jsonify({'error': 'File type not allowed'}), 400

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)


main = Blueprint('main', __name__)

@main.route('/')
def index():
    return 'Index'

@main.route('/profile')
def profile():
    return 'Profile'