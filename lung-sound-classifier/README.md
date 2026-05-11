# 🫁 LungAI — Deep Learning–Based Respiratory Disease Classification

A complete web application that classifies respiratory diseases from lung sound recordings using a **lightweight Inception-based CNN (RDLINet-inspired)** and **log-mel spectrogram** features.

**Disease Classes:** Asthma · COPD · Heart Failure · Normal · Pleural Effusion · Pneumonia

---

## 📂 Project Structure

```
lung-sound-classifier/
├── app.py                  ← Flask web server (main entry point)
├── train.py                ← Model training script
├── cnn_model.py            ← CNN architecture (RDLINet-inspired)
├── preprocess.py           ← Audio preprocessing pipeline
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
├── model/                  ← Saved model files (created after training)
│   ├── lung_sound_model.keras
│   ├── best_model.keras
│   ├── model_config.json
│   ├── training_history.png
│   └── confusion_matrix.png
│
├── dataset/                ← YOUR AUDIO DATASET (you create this)
│   ├── Asthma/
│   │   ├── patient001.wav
│   │   └── ...
│   ├── COPD/
│   ├── Heart_Failure/
│   ├── Normal/
│   ├── Pleural_Effusion/
│   └── Pneumonia/
│
├── templates/
│   └── index.html          ← Frontend HTML
│
└── static/
    ├── css/style.css       ← Stylesheet
    ├── js/main.js          ← Frontend JavaScript
    └── uploads/            ← Temporary upload folder (auto-created)
```

---

## 🚀 Setup Instructions (Windows)

### Step 1: Install Python (if not already installed)
- Download Python 3.10+ from https://www.python.org/downloads/
- During installation, **CHECK** "Add Python to PATH"

### Step 2: Open Command Prompt
Press `Win + R`, type `cmd`, press Enter.

### Step 3: Navigate to project folder
```bash
cd path\to\lung-sound-classifier
```

### Step 4: Create virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 5: Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow installation may take a few minutes. If you have a GPU,
> install `tensorflow[and-cuda]` instead for faster training.

### Step 6: Prepare your dataset
Create the `dataset/` folder with subfolders for each disease class:

```
dataset/
├── Asthma/          ← Put asthma audio files here (.wav, .mp3)
├── COPD/            ← Put COPD audio files here
├── Heart_Failure/   ← Put heart failure audio files here
├── Normal/          ← Put normal/healthy audio files here
├── Pleural_Effusion/← Put pleural effusion audio files here
└── Pneumonia/       ← Put pneumonia audio files here
```

Each folder should contain audio recordings (.wav, .mp3, .ogg, .flac) of
lung sounds for that disease class.

### Step 7: Train the model
```bash
python train.py --data_dir dataset --epochs 50 --batch_size 32
```

This will:
1. Preprocess all audio files (resample, denoise, normalize)
2. Generate mel spectrograms
3. Train the CNN model
4. Save the model to `model/lung_sound_model.keras`
5. Generate training plots and confusion matrix

### Step 8: Run the web application
```bash
python app.py
```

### Step 9: Open in browser
Go to: **http://127.0.0.1:5000**

Upload a lung sound file and get instant classification results!

---

## 🎮 Demo Mode

If you run `python app.py` **without training first**, the app will work in
**Demo Mode** — it will accept audio uploads and show the full UI, but
predictions will be random. This is useful for testing the frontend.

---

## 🏗️ Architecture Overview

```
Audio File (.wav/.mp3)
    │
    ▼
┌─────────────────────┐
│   PREPROCESSING     │
│  • Resample (22050) │
│  • Remove silence   │
│  • Normalize [-1,1] │
│  • 5s snippets      │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  FEATURE EXTRACTION │
│  Log-Mel Spectrogram│
│  128×128×3 image    │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────────────────────┐
│  CNN CLASSIFICATION (RDLINet)       │
│                                     │
│  Conv2D(32) → BN → MaxPool         │
│  Conv2D(64) → BN → MaxPool         │
│  Inception Block 1 (32, 48, 16)    │
│  Inception Block 2 (64, 96, 32)    │
│  MaxPool → Dropout(0.3)            │
│  Inception Block 3 (96, 128, 48)   │
│  GlobalAvgPool                      │
│  Dense(256) → Dropout(0.5)         │
│  Dense(128) → Dropout(0.4)         │
│  Softmax (6 classes)               │
└─────────────────────────────────────┘
          │
          ▼
  Predicted Disease + Confidence %
```

---

## 📊 Training Options

```bash
# Basic training
python train.py

# Custom options
python train.py --data_dir my_data --epochs 100 --batch_size 16 --learning_rate 0.0005

# All options:
#   --data_dir       Path to dataset folder (default: dataset)
#   --epochs         Number of training epochs (default: 50)
#   --batch_size     Batch size (default: 32)
#   --learning_rate  Initial learning rate (default: 0.001)
#   --output_dir     Where to save the model (default: model)
```

---

## 🔧 Technology Stack

| Component          | Technology                    |
|--------------------|-------------------------------|
| Language           | Python 3.10+                  |
| Deep Learning      | TensorFlow / Keras            |
| Audio Processing   | Librosa                       |
| Web Framework      | Flask                         |
| Frontend           | HTML5, CSS3, JavaScript       |
| Model Architecture | CNN (Inception-based RDLINet) |
| Feature            | Log-Mel Spectrogram (128×128) |

---

## 📈 Expected Performance (from IEEE Base Paper)

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 96.60% |
| Precision | 96.40% |
| Recall    | 96.20% |
| F1-Score  | 96.30% |

*Results depend on your dataset size and quality.*

---

## 🔒 Privacy

- Uploaded audio files are **deleted immediately** after analysis
- No data is stored or sent to external servers
- All processing happens locally on your machine

---

## 📚 Base Paper Reference

> A. Roy and U. Satija, "RDLINet: A Novel Lightweight Inception Network for
> Respiratory Disease Classification Using Lung Sounds," *IEEE Transactions on
> Instrumentation and Measurement*, vol. 72, pp. 1–13, 2023.

---

## ⚠️ Medical Disclaimer

This tool is a **clinical decision support system** and does **NOT** replace
professional medical diagnosis. Always consult a qualified healthcare
provider for medical decisions.
