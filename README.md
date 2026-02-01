# Road Anomaly Detection Using Triplet Network

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Project Overview

This project develops a deep learning model for detecting road anomalies (e.g., potholes, cracks) to enhance road safety and infrastructure maintenance. Instead of traditional classification, we use **metric learning** via a **triplet network** to learn an embedding space where similar road images (normal or anomalous) are close, and dissimilar ones are far apart.

- **Approach**: Train on anchor-positive-negative triplets to embed images into a 128D space.
- **Key Achievement**: 96.44% triplet accuracy on validation.
- **Deployment**: Flask web app for real-time uploads and anomaly detection (distance > threshold = anomaly).
- **Why Triplet?**: Handles imbalanced data, focuses on similarity (not labels), robust to variations (lighting, angles).
- **Challenges Overcome**: Model selection (YOLO/Faster R-CNN too complex), data imbalance, loss tuning, compute limits.

The system aligns with AI for infrastructure goals, using embeddings for anomaly detection without explicit bounding boxes.

## 📦 Dataset

- **RDD-2022** (Road Damage Dataset 2022 from Kaggle).
- **Size**: 26,869 images (100% train data sampled).
  - Anomalous: 18,772 (potholes, cracks).
  - Normal: 8,097.
- **Preprocessing**:
  - Resize: 224x224.
  - Augmentations: Horizontal flip, random brightness/contrast.
  - Normalization: Mean/std (0.5, 0.5, 0.5).
- **Triplets**: 1,600 (800 anomalous anchors + positives/negatives; 800 normal). Balanced to avoid skew.

## 🧠 Model Architecture

- **Backbone**: ResNet18 (pretrained on ImageNet, `weights='IMAGENET1K_V1'`).
  - Remove final FC layer.
  - Output: 512D features.
- **Embedding Head**: 
  - Linear(512 → 256) → ReLU → Linear(256 → 128).
- **Full Network**: TripletNet – processes (anchor, positive, negative) in parallel.
- **Why ResNet18?**: Efficient (fewer params than VGG), residuals for stable fine-tuning, suits triplet computation (×3 inputs).

## ⚙️ Training

- **Transfer Learning**: Start from pretrained ResNet18.
- **Fine-Tuning**: All layers trainable (no freezing).
- **Loss**: TripletMarginLoss (margin=1.0, p=2 Euclidean distance).
  - Better than contrastive/cross-entropy for similarity.
- **Optimizer**: Adam (lr=0.001).
- **Hyperparams**: 70 epochs, batch=32, GPU (T4).
- **Final Loss**: Avg. 0.0985 (converged well).

## 📊 Evaluation

- **Metric**: Triplet Accuracy – % where dist(anchor, positive) < dist(anchor, negative).
  - Achieved: **96.44%**.
- **Visualizations**:
  - Distance histograms: Clear separation (anchor-positive < margin < anchor-negative).
  - Embeddings: Similar images cluster; anomalies separate.
- **Anomaly Detection**: Compare test embedding to reference set (5 normal images).
  - Avg. distance > 2.5 = "Anomaly Found" (tunable; web app uses 1.0 for sensitivity).
- **Test Cases**: Real-world images classified correctly (e.g., cracked roads >3.0; smooth <2.0).

## 🌐 Web Deployment

- **Framework**: Flask.
- **Functionality**: Upload road image → Compute embedding → Compare to reference ("ref.jpg") → Display status/distance.
- **Threshold**: >3.0 = Anomaly (red); else No Anomaly (green).
- **UI**: Futuristic design with road background, Zewail logo watermark.
- **Bonus**: Meets deployment criteria for extra points.

