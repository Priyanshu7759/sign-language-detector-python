# Sign Language Detector

A machine learning project that detects and classifies sign language gestures using computer vision and hand pose estimation.

## Features

- Real-time sign language gesture recognition from webcam
- Supports 36 different sign language classes (0-35)
- Random Forest classifier for high accuracy
- Hand pose estimation using MediaPipe
- Webcam-based data collection for new gestures
- Model evaluation and accuracy metrics

## Project Structure

```
.
├── collect_imgs.py          # Collect training images from webcam
├── create_dataset.py        # Process images and create dataset
├── train_classifier.py      # Train Random Forest model
├── inference_classifier.py  # Real-time gesture detection
├── accuracy.py              # Evaluate model accuracy
├── model.p                  # Trained model (pickle format)
├── requirements.txt         # Python dependencies
└── data/                    # Training dataset (0-35 directories)
```

## Requirements

- Python 3.7+
- OpenCV 4.7.0.68
- MediaPipe 0.9.0.1
- scikit-learn 1.2.0

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Collect Training Data

```bash
python collect_imgs.py
```

### 2. Create Dataset

```bash
python create_dataset.py
```

### 3. Train Model

```bash
python train_classifier.py
```

### 4. Run Inference

```bash
python inference_classifier.py
```

### 5. Check Accuracy

```bash
python accuracy.py
```

## How It Works

1. **Data Collection**: Captures images from webcam for each gesture class
2. **Feature Extraction**: Uses MediaPipe to extract hand landmarks
3. **Dataset Creation**: Processes images into feature vectors
4. **Model Training**: Trains a Random Forest classifier on extracted features
5. **Inference**: Real-time recognition of gestures through webcam

## Author

Sign Language Detector Team

## License

MIT
