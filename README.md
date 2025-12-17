# Food Image Classification - Group 9

A deep learning project for classifying food images into 11 categories using EfficientNetB0 with transfer learning.

## 📋 Project Overview

This project implements a food image classification system using deep learning. We trained an EfficientNetB0 model (with transfer learning and fine-tuning) to classify food images into 11 categories with ~93% accuracy.

### Food Categories (11 Classes)
- Bread
- Dairy product
- Dessert
- Egg
- Fried food
- Meat
- Noodles-Pasta
- Rice
- Seafood
- Soup
- Vegetable-Fruit

## 🏗️ Project Structure

```
AIY4S1ML/
│
├── app.py                      # Flask backend for web demo
├── templates/
│   └── index.html             # Web interface (HTML + Bootstrap)
│
├── final_foodimage.ipynb      # Main training notebook
│
├── saved_models/              # Trained model weights and visualizations
│   ├── model_c_efficientnet_finetuned_weights.h5
│   ├── efficientnetb0_training_history.png
│   ├── confusion_matrix_final_model.png
│   └── per_class_performance_final_model.png
│
├── data/                      # Dataset (training/validation/evaluation)
│   ├── training/
│   ├── validation/
│   └── evaluation/
│
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Setup Instructions

### 1. Prerequisites
- Python 3.10
- GPU recommended (NVIDIA with CUDA support)

### 2. Install Dependencies

```bash
# Create virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\activate  # On Windows
source .venv/bin/activate  # On Mac/Linux

# Install required packages
pip install -r requirements.txt
```

### 3. Dataset Setup

Place your dataset in the `data/` folder with the following structure:
```
data/
├── training/
│   ├── Bread/
│   ├── Dairy product/
│   ├── Dessert/
│   └── ... (11 classes total)
├── validation/
│   └── ... (same 11 classes)
└── evaluation/
    └── ... (same 11 classes)
```

## 🎯 Training the Model

Open and run `final_foodimage.ipynb` in Jupyter Notebook or VS Code:

```bash
jupyter notebook final_foodimage.ipynb
```

The notebook includes:
1. **Setup & Imports** - GPU configuration and library imports
2. **Data Loading** - ImageDataGenerator with model-specific preprocessing
3. **Model Building** - EfficientNetB0 architecture
4. **Training** - Initial training (10 epochs)
5. **Fine-Tuning** - Unfreezing top layers (10 additional epochs)
6. **Evaluation** - Confusion matrix, classification report, visualizations

## 🌐 Running the Web Demo

After training, run the Flask app:

```bash
python app.py
```

Then open your browser to:
```
http://localhost:5000
```

Upload a food image and get predictions with confidence scores!

## 🧠 Model Architecture

**Final Model: EfficientNetB0 (Transfer Learning)**

- **Base Model**: EfficientNetB0 pre-trained on ImageNet
- **Custom Head**: 
  - GlobalAveragePooling2D
  - Dense(256, activation='relu')
  - BatchNormalization
  - Dropout(0.5)
  - Dense(11, activation='softmax')

### Training Configuration
- **Image Size**: 224×224
- **Batch Size**: 32
- **Initial Training**: 10 epochs, learning rate 0.001
- **Fine-Tuning**: 10 epochs, learning rate 0.00001
- **Optimizer**: Adam
- **Loss**: Categorical Cross-Entropy
- **Callbacks**: EarlyStopping, ModelCheckpoint

## 📊 Results

| Model | Test Accuracy |
|-------|---------------|
| Custom CNN (Baseline) | ~45-55% |
| MobileNetV3Large (Experiment) | ~75-85% |
| **EfficientNetB0 (Final)** | **~93%** |

## 🛠️ Tech Stack

**Training:**
- Python 3.10
- TensorFlow 2.10 / Keras
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn
- Jupyter Notebook

**Demo App:**
- Flask (Backend)
- HTML + Bootstrap 5 (Frontend)
- Pillow (Image Processing)

**Hardware:**
- NVIDIA RTX 3070 Ti GPU

## 👥 Team

**Group 9** - Food Image Recognition Project

## 📝 License

This project is for educational purposes.

---