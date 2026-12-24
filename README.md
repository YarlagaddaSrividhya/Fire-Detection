# 🔥 Fire Accident Detection Using YOLO and Computer Vision

## 📌 Overview

Fire Accident Detection is a computer vision project that uses the **YOLO (You Only Look Once)** object detection algorithm to identify visible signs of fire in images and video streams.

The project aims to support early fire detection and improve safety monitoring through automated visual analysis using deep learning techniques.

## 🎯 Objectives

- Detect visible fire using a deep learning-based object detection model.
- Identify the location of detected fire using bounding boxes.
- Explore the application of artificial intelligence in fire hazard monitoring.
- Reduce reliance on continuous manual observation.
- Support early identification of potential fire hazards.

## ✨ Key Features

- **YOLO-Based Object Detection:** Uses YOLO to identify visible fire in visual inputs.
- **Computer Vision:** Processes and analyzes images and video streams.
- **Fire Localization:** Highlights detected fire regions using bounding boxes.
- **Confidence Scores:** Displays confidence scores for fire predictions.
- **Visual Monitoring:** Supports automated monitoring of potential fire hazards.
- **Real-Time Detection:** Potential for real-time monitoring, depending on the model and hardware.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| YOLO | Deep learning-based object detection |
| Computer Vision | Visual input processing and analysis |
| OpenCV | Image and video processing |

## ⚙️ Project Workflow

1. **Input Acquisition:** Capture or load an image or video as input.
2. **Preprocessing:** Prepare the visual input for the YOLO model.
3. **Object Detection:** Perform detection using trained YOLO model weights.
4. **Fire Identification:** Identify fire predictions and their confidence scores.
5. **Fire Localization:** Highlight detected fire regions using bounding boxes.
6. **Visualization:** Display the detection results for visual monitoring.

## 🚀 Getting Started

### Prerequisites

- Python installed on your system.
- Visual Studio Code.
- Git.
- Required Python libraries.
- Trained YOLO model weights.

### Installation and Execution

**Step 1: Clone the repository**

```bash
git clone <your-github-repository-url>
```

**Step 2: Navigate to the project folder**

```bash
cd Fire-Accident-Detection-Using-YOLO
```

**Step 3: Install the required dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Ensure the trained YOLO model weights are available**

Place your trained model weights in the appropriate project directory.

**Step 5: Run the application**

```bash
python app.py
```

*Note: Replace `app.py` with your actual main Python script filename if it is different.*

## 🏢 Applications

- Industrial safety monitoring.
- Residential and commercial building surveillance.
- Public infrastructure monitoring.
- Fire hazard monitoring in workplaces.
- Computer vision research and demonstrations.

## ⚠️ Limitations

- Detection performance depends on the quality and diversity of training data.
- Lighting conditions and camera quality can affect detection accuracy.
- Poor visibility and environmental conditions may impact predictions.
- False detections and missed detections are possible.
- Performance depends on hardware capabilities and model configuration.

**Disclaimer:** This project is an educational prototype and should not be considered a replacement for certified fire detection systems, fire alarms, or emergency safety equipment.

## 🔮 Future Enhancements

- Integration of smoke detection.
- Emergency notifications through email or SMS.
- Live CCTV camera integration.
- Incident logging and monitoring dashboard.
- Video recording during fire detection.
- Improved model performance under challenging lighting conditions.

## 📝 Conclusion

This project demonstrates how YOLO and computer vision can be applied to fire hazard detection. By leveraging deep learning-based object detection, the system aims to identify visible fire hazards and support automated visual safety monitoring.

It highlights the potential of artificial intelligence and computer vision in developing intelligent fire detection and early warning applications.

---

**Developed using Python, YOLO, and Computer Vision.**
