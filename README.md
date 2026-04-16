# Malnutrition-Detection-using-fusion-model
Built a multimodal AI system for malnutrition detection using GLCM texture features, MobileNetV3 embeddings, and TabNet. Combined all features through fusion and trained a neural network to classify individuals as healthy or non-healthy with improved prediction performance.

## Overview
This project detects whether a person is **Healthy or Non-Healthy** using a combination of:
- Image features
- Texture features via GLCM (Gray Level Co-occurance Matrix)


It uses a **multimodal fusion approach** to improve prediction accuracy.

---

## Tech Stack
- Python
- TensorFlow / Keras
- PyTorch TabNet (or TensorFlow TabNet if used)
- OpenCV / skimage (for GLCM)
- NumPy, Pandas
- Matplotlib

---

## Model Architecture

### 1. Image Processing (MobileNetV3)
- Extracts deep features from images
- Uses attention mechanisms
- Outputs a **128-dimensional feature vector**

### 2. Texture Feature Extraction (GLCM)
- Extracted features like:
  - Energy
  - Homogeneity
  - Contrast
  - Correlation

### 3. Tabular Data Processing (TabNet)
- Learns from texture data
- Outputs a probablity vector which contains the probablities 

### 4. Feature Fusion
- Concatenates:
  - MobileNetV3 128-dimensional feature vector
  - TabNet probabilities
- Passed into a **fully connected neural network**

### 5. Final Classification
- Output: **Healthy / Non-Healthy**

---

## Workflow
1. Collect and preprocess image + tabular data  
2. Extract GLCM texture features  
3. Generate image embeddings using MobileNetV3  
4. Train TabNet on GLCM texture data and predict the probablities 
5. Concatenate the image embeddings with the probablities
6. Train final classifier (Fully Connected Layers)

