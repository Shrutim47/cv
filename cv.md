# 🚗 Hybrid ANPR System (CNN + Transformer)

## 📌 Project Overview

This project implements an **end-to-end Automatic Number Plate Recognition (ANPR) system** using a hybrid **Computer Vision + Deep Learning architecture (CNN + Transformer)**.

The system detects, extracts, and recognizes vehicle number plates from images and provides **analytics for parking management**.

---

## 🎯 Problem Statement

Design and implement an intelligent number plate recognition system that:

* Detects number plates from vehicle images
* Extracts plate regions using classical CV techniques
* Recognizes characters using deep learning
* Provides analytics such as duplicate detection and parking insights

---

## 🗂️ Dataset

* Primary Dataset: Indian Number Plates Dataset (Kaggle)

* Data Split:

  * Training: 70%
  * Validation: 15%
  * Testing: 15%

* Additional:

  * Real-world parking lot images used for final evaluation

---

## ⚙️ System Architecture

### 🔹 Pipeline Overview

```
Input Image → Preprocessing → Plate Extraction → CNN → Transformer → Plate Text → Analytics
```

---

## 🖼️ Data Preprocessing

### ✔ Image Processing

* Resizing (224 × 224)
* Normalization (0–1 scaling)

### ✔ Data Augmentation

* Rotation
* Blur
* Brightness variation

### ✔ Annotation Verification

* Ensured correct bounding boxes and labels

---

## 🔍 Computer Vision-Based Plate Extraction

### 🔸 Segmentation Techniques

* Thresholding (to isolate bright regions)
* Region Growing (seed-based expansion)
* Edge Detection (Canny + Contours)

### 🔸 Feature Extraction

* Harris Corner Detection
* Detection of:

  * Plate boundaries
  * Character junctions

### 🔸 Combined Approach

* Segment candidate plate region
* Detect corners within region
* Approximate rectangular boundary
* Optional: Perspective correction

✅ **Outcome:** Improved plate localization before model input

---

## 🤖 Model Architecture

### 🔹 CNN Backbone

* Model: ResNet18 (Pretrained)
* Purpose: Feature extraction

### 🔹 Transformer Module

* Encoder-Decoder architecture
* Sequence prediction of characters

### 🔹 Final Pipeline

```
Image → CNN Features → Transformer → Predicted Plate Number
```

---

## 🏋️ Model Training

### 🔹 Loss Functions

* CTC Loss (for sequence prediction)

### 🔹 Evaluation Metrics

* Character Accuracy
* Full Plate Accuracy

---

## 📊 Post-Processing & Analytics

### 🔹 Duplicate Detection

* Levenshtein Distance
* Removes similar/repeated plate entries

### 🔹 Location Intelligence

* Mapping plates to:

  * Parking zones
  * Entry timestamps

---

## 🚀 System Features

* Real-time inference
* Vehicle tracking across frames
* Parking occupancy estimation

---

## 🌐 API Deployment

### 🔹 Framework

* FastAPI

### 🔹 Endpoint

```
POST /predict
```

### 🔹 Sample Response

```json
{
  "plate": "MH12AB1234"
}
```

---

## 🐳 Cloud Deployment

### 🔹 Tools Used

* Docker (containerization)
* GitHub (version control)

### 🔹 CI/CD

* GitHub Actions:

  * Automated training
  * Testing
  * Deployment

### 🔹 Cloud Platforms (Planned)

* AWS / GCP / Azure

---

## 📈 Monitoring

* Model drift tracking
* API latency monitoring
* Accuracy tracking over time

---

## 📂 Project Structure

```
Hybrid-ANPR-CNN-Transformer/
│
├── data/
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── utils/
├── api/
├── outputs/
├── notebooks/
├── README.md
├── requirements.txt
```

---

## 📸 Results

### 🔹 Sample Input

(Add screenshot here)

### 🔹 Detected Plate Region

(Add screenshot here)

### 🔹 Final Output

```
Detected Plate: MH12AB1234
```

---

## 🔗 GitHub Repository

(Add your repo link here)

---

## 👨‍💻 Technologies Used

* Python
* OpenCV
* PyTorch / TensorFlow
* FastAPI
* Docker

---

## ✅ Conclusion

This project demonstrates a complete pipeline for **automatic number plate recognition** using a hybrid approach combining:

* Classical Computer Vision
* Deep Learning (CNN + Transformer)

It successfully achieves:

* Accurate plate detection
* Reliable character recognition
* Useful parking analytics

---

## 🔮 Future Improvements

* Improve accuracy using larger datasets
* Deploy on Kubernetes
* Add real-time CCTV integration
* Implement advanced vehicle tracking

---
