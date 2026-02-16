# 🚦 Smart Traffic Monitoring & Vehicle Detection using YOLOv8

An end-to-end computer vision project for real-time vehicle detection, classification, and traffic analysis using the YOLOv8 object detection model.

This system detects and classifies multiple vehicle types from images and videos, performs vehicle counting, and estimates traffic density.

---

## 📌 Project Overview

Traffic monitoring is a critical component of intelligent transportation systems. Manual monitoring is inefficient and error-prone. This project leverages deep learning-based object detection (YOLOv8) to automate vehicle detection and analytics.

The model is trained on a custom Roboflow dataset containing annotated vehicle images across multiple classes.

---

## 🚗 Supported Classes

The model detects the following vehicle categories:

- Car
- Bus
- Truck
- Motorcycle
- Bicycle
- Autorickshaw

---

## 🧠 Key Features

✅ Multi-class vehicle detection  
✅ Real-time inference on images & videos  
✅ Vehicle counting logic  
✅ Traffic density estimation  
✅ Streamlit-based interface  
✅ Custom dataset training  

---

## 🏗️ System Architecture

The project pipeline:

1. Dataset Preparation (Roboflow)
2. Annotation Conversion (YOLO format)
3. Model Training (YOLOv8)
4. Model Evaluation (Precision, Recall, mAP)
5. Inference Pipeline (OpenCV)
6. Web Interface (Streamlit)

---

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Model:** YOLOv8 (Ultralytics)
- **Computer Vision:** OpenCV
- **UI:** Streamlit
- **Dataset Tool:** Roboflow

---

## 📂 Project Structure

smart-traffic-yolo/
│── dataset/
│ ├── images/
│ ├── labels/
│ └── data.yaml
│
│── models/
│ └── best.pt
│
│── src/
│ ├── detect.py
│ ├── app.py
│ └── utils.py
│
│── requirements.txt
│── README.md


---

## ⚙️ Installation

Clone repository:

```bash
git clone https://github.com/your-username/smart-traffic-yolo.git
cd smart-traffic-yolo

Create virtual environment:

python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows

Install dependencies:

pip install -r requirements.txt

🚀 Running the Project
▶ Image / Video Detection
python src/detect.py

▶ Streamlit Web App
streamlit run src/app.py

📊 Model Evaluation Metrics

The trained YOLOv8 model is evaluated using standard object detection metrics:

Precision

Recall

mAP@50

mAP@50–95

IoU (Intersection over Union)

Example validation results:

Metric	Value
Precision	0.629
Recall	0.535
mAP@50	0.603
mAP@50–95	0.435
📈 Results

The model successfully performs multi-class vehicle detection with strong performance on common classes such as Car and Motorcycle.

Performance variations observed for underrepresented classes highlight dataset imbalance effects.

⚠ Limitations

Class imbalance affects detection accuracy

Small dataset size limits generalization

CPU inference slower than GPU

🔮 Future Improvements

⭐ Larger & balanced dataset
⭐ Model optimization & pruning
⭐ GPU deployment
⭐ Cloud-based inference
⭐ Traffic analytics dashboard

🎯 Learning Outcomes

This project demonstrates practical understanding of:

✔ Object Detection
✔ Deep Learning Model Training
✔ Dataset Handling & Annotation
✔ Model Evaluation Metrics
✔ Computer Vision Pipelines
✔ ML Application Development
