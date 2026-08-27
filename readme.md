# AntiSpoofWeb — Face Liveness Detection

A web-based **Face Liveness Detection / Anti-Spoofing system** designed to distinguish between real faces and spoofing attempts such as photos or replayed images. The system uses **MiniFASNetV2** for liveness classification and a face detection model to locate faces from camera frames.

## Features

* 🎥 Real-time camera access through the web browser
* 👤 Automatic face detection and face cropping
* 🛡️ Face liveness / anti-spoofing using **MiniFASNetV2**
* ⚡ ONNX Runtime-based model inference
* 🌐 Backend API for processing camera frames
* 📊 Returns liveness result and confidence information
* 💻 Designed for CPU-based inference

## System Architecture

```text
Chrome Browser
      │
      │ Camera Frame
      ▼
Face Detection
      │
      │ Face Bounding Box
      ▼
Face Crop & Preprocessing
      │
      │ 80 × 80 Face Image
      ▼
MiniFASNetV2
      │
      ▼
Liveness Classification
      │
      ├── REAL
      └── SPOOF
      │
      ▼
API Response
      │
      ▼
Chrome Browser
```

## Project Structure

```text
AntiSpoofWeb/
│
├── backend/
│   └── app.py
│
├── models/
│   ├── minifasnet_v2.onnx
│   └── <face-detector-model>
│
├── frontend/
│   └── ...
│
├── requirements.txt
├── README.md
└── .gitignore
```

> **Note:** Model files may not be included in the GitHub repository if they exceed GitHub's standard file-size limits. Download the required models separately and place them inside the `models/` directory.

## Requirements

* Windows, Linux, or macOS
* Python 3.x
* Webcam
* Modern web browser such as Google Chrome
* Internet connection for installing Python dependencies and downloading required models

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/xbdul-raffay/AntiSpoofWeb.git
cd AntiSpoofWeb
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Add the model files

Place the required model files inside:

```text
models/
```

For example:

```text
models/
├── minifasnet_v2.onnx
└── <face-detector-model>
```

Make sure the filenames match the paths configured in the backend.

## Running the Application

Start the backend from the project directory:

```powershell
python backend/app.py
```

The backend will start on the configured local host and port.

Open the web application in Google Chrome and allow **camera access** when prompted.

The browser captures camera frames and sends them to the backend for face detection and liveness analysis.

## Liveness Detection Process

The system processes each frame through the following stages:

1. Capture a frame from the browser camera.
2. Detect the face in the frame.
3. Extract the detected face region.
4. Resize and preprocess the face to the required model input size.
5. Pass the processed face to MiniFASNetV2.
6. Run inference using ONNX Runtime.
7. Interpret the model output.
8. Return the liveness result and confidence to the browser.

## Model

### MiniFASNetV2

MiniFASNetV2 is the anti-spoofing model used for liveness classification.

The model receives a processed face image and produces classification outputs that are used to determine whether the detected face is considered **REAL** or **SPOOF**.

The deployment version of the model is provided in **ONNX format**, allowing inference through ONNX Runtime without requiring the original PyTorch training environment.

## API

The backend exposes an API endpoint for liveness processing.

Example request flow:

```text
Browser Camera
      ↓
Capture Frame
      ↓
POST /api/liveness
      ↓
Face Detection
      ↓
MiniFASNetV2
      ↓
Prediction
      ↓
JSON Response
```

Example response:

```json
{
  "result": "REAL",
  "confidence": 0.98,
  "face_detected": true
}
```

The exact response fields may vary depending on the current backend implementation.

## Important Notes

* The system requires sufficient lighting for reliable face detection.
* The face should be large enough in the camera frame for reliable liveness classification.
* Face detection distance depends on the selected detector, camera resolution, lens, lighting, and face size.
* A face detector detecting a distant face does not guarantee reliable liveness classification because MiniFASNet still requires sufficient facial detail.
* For best results, use a 720p or 1080p webcam.
* Do not commit virtual environments, API keys, `.env` files, or unnecessary generated files to the repository.

## Development

The project separates the main components:

```text
Frontend
   │
   │ Camera
   ▼
Backend API
   │
   ├── Face Detection
   │
   └── Liveness Detection
           │
           ▼
      MiniFASNetV2
```

This separation allows the face detector to be replaced or upgraded without requiring changes to the MiniFASNetV2 liveness model.

## License

This project is intended for development and research purposes. Check the licenses of the original models and repositories before using the system commercially.

## Author

**Rafay Khalid**

GitHub:
https://github.com/xbdul-raffay
