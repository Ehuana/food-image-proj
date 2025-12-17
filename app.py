"""
Food Image Classification - Flask Backend
Group 9 - Uses EfficientNetB0
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import io

# TensorFlow imports
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Input
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)

# Configuration
IMG_SIZE = (224, 224)
NUM_CLASSES = 11

# Class labels
CLASS_NAMES = [
    "Bread", "Dairy product", "Dessert", "Egg", "Fried food",
    "Meat", "Noodles-Pasta", "Rice", "Seafood", "Soup", "Vegetable-Fruit"
]

# Build and load model at startup
print("Building model architecture...")
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Match fine-tuning configuration: unfreeze layers after first 100
base_model.trainable = True
for layer in base_model.layers[:100]:
    layer.trainable = False

inputs = Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
outputs = Dense(NUM_CLASSES, activation='softmax')(x)
model = Model(inputs, outputs)

print("Loading trained weights...")
try:
    model.load_weights('saved_models/model_c_efficientnet_finetuned_best.h5')
    print("Loaded fine-tuned checkpoint weights!")
except:
    try:
        model.load_weights('saved_models/model_c_efficientnet_finetuned_weights.h5')
        print("Loaded fine-tuned weights!")
    except:
        try:
            model.load_weights('saved_models/model_c_efficientnet_weights.h5')
            print("Loaded initial weights!")
        except:
            print("Warning: Could not load weights. Using ImageNet weights only.")
print("Model ready!")


def preprocess_image(image_bytes):
    """Preprocess image for EfficientNetB0 prediction."""
    # Open image from bytes
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    # Resize to target size
    image = image.resize(IMG_SIZE)
    # Convert to array
    img_array = np.array(image)
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    # Apply EfficientNet preprocessing
    img_array = preprocess_input(img_array)
    return img_array


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and return prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Read and preprocess image
        image_bytes = file.read()
        processed_image = preprocess_image(image_bytes)
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        probabilities = predictions[0]
        
        # Get predicted class and confidence
        predicted_idx = np.argmax(probabilities)
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = float(probabilities[predicted_idx]) * 100
        
        return jsonify({
            'predicted_class': predicted_class,
            'confidence': round(confidence, 2)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
