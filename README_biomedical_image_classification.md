
# 🧠 Biomedical Image Classification — Pneumonia Detection from Chest X-Rays  
A deep learning system that automatically detects **Pneumonia** from **chest X-ray images** using **VGG16 transfer learning** and provides **explainability** using **Grad-CAM heatmaps**.

This project demonstrates strong skills in **computer vision**, **medical AI**, **deep learning**, **model evaluation**, and **explainability** — suitable for research labs, healthcare AI teams, and ML engineering roles.

---

## 📌 Project Overview
Pneumonia is a serious lung infection that often requires fast diagnosis using chest X-rays. Manual interpretation is time-consuming and prone to error.

This project builds a deep learning model that:

✔ Classifies X-ray images into **NORMAL** or **PNEUMONIA**  
✔ Uses **transfer learning (VGG16)** for high accuracy  
✔ Generates **Grad-CAM heatmaps** showing *which lung regions* influenced the prediction  
✔ Provides scripts for inference on new images  
✔ Uses real medical data from the Kaggle Chest X-Ray Pneumonia Dataset  

---

## 📁 Project Structure
```
biomedical-image-classification/
│
├── data/
│   └── chest_xray/
│       ├── train/
│       ├── test/
│       └── val/
│
├── models/
│   ├── vgg16_pneumonia_best.h5
│   └── vgg16_pneumonia_final.h5
│
├── src/
│   ├── train_vgg16.py
│   ├── predict.py
│   └── grad_cam.py
│
└── README.md
```

---

## 🏥 Dataset
Dataset: **Chest X-Ray Images (Pneumonia)**  
Source: Kaggle  
Classes:
- **NORMAL**
- **PNEUMONIA**

Sample size:
- **Train:** 5,216 images  
- **Validation:** 16 images  
- **Test:** 624 images  

---

## 🚀 Model

### **Architecture**
- VGG16 pretrained on ImageNet  
- All convolutional layers **frozen**  
- Custom classifier head:
  - Global Average Pooling  
  - Dense(128, ReLU)  
  - Dropout(0.3)  
  - Dense(1, Sigmoid)

### **Training Parameters**
- Epochs: 5  
- Batch size: 32  
- Image resolution: 160×160  
- Optimizer: Adam  
- Loss: Binary Crossentropy  
- Metrics: Accuracy, AUC  

---

## 📊 Model Performance

### **Validation**
| Metric | Score |
|--------|--------|
| Accuracy | **93.75%** |
| AUC | **0.984** |

### **Test Performance**
| Metric | Score |
|--------|--------|
| Accuracy | **82.53%** |
| AUC | **0.935** |

---

## 🔥 Grad-CAM Explainability

Grad-CAM is used to visualize the lung regions contributing to the model’s decision.

- Red = highest activation (potential pneumonia areas)  
- Blue = low activation  

This helps clinicians interpret *why* the model predicted pneumonia.

---

## 🖥️ How to Train the Model

```bash
python src/train_vgg16.py
```

This script:
- Loads dataset  
- Preprocesses images  
- Trains the VGG16 model  
- Saves the best and final model  

---

## 🔍 Predicting on New Images

Edit your image path inside `predict.py`, then run:

```bash
python src/predict.py
```

Output example:

```
[RESULT] Predicted label: PNEUMONIA
Pneumonia probability: 0.9996
```

---

## 🔥 Generate Grad-CAM Visualization

```bash
python src/grad_cam.py
```

---

## 🧪 Technologies Used
- TensorFlow / Keras  
- OpenCV  
- NumPy  
- Matplotlib  
- Grad-CAM visualization  

---

## 🏆 Key Skills Demonstrated
- Convolutional Neural Networks  
- Transfer Learning  
- Model Explainability (Grad-CAM)  
- Medical Image Processing  
- Binary Classification  
- Model Evaluation & AUC  

---

## 📘 Summary
This project demonstrates a fully functional medical AI pipeline for pneumonia detection, including:

✔ Real dataset  
✔ Deep learning model  
✔ Evaluation  
✔ Explainability  
✔ Deployment-ready prediction script  

Perfect for ML portfolios, research labs, and healthcare AI roles.
