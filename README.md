# 🏥 Skin Disease Classifier

A deep learning-based web application for classifying skin diseases using ResNet50 transfer learning. This project uses Streamlit for the user interface and PyTorch for the ML model.

---

## 📋 Table of Contents

- [Features](#features)
- [Supported Diseases](#supported-diseases)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Details](#model-details)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## ✨ Features

- **Single Image Prediction**: Upload one image and get instant classification
- **Batch Processing**: Analyze multiple images at once
- **Confidence Scores**: See probability distribution for all classes
- **Unknown Disease Detection**: Identifies when confidence is below threshold
- **Disease Information**: Detailed info on symptoms, contagiousness, and recommended actions
- **CSV Export**: Download batch results as CSV file
- **Dark Mode UI**: Professional, easy-on-the-eyes interface
- **GPU Support**: Automatically detects and uses CUDA if available

---

## 🦠 Supported Diseases

The model can classify the following conditions:

1. **🔴 Chickenpox** - Viral infection causing itchy blisters and fever
2. **🟠 Measles** - Highly contagious respiratory infection
3. **🟡 Monkeypox** - Zoonotic disease with rash and fever
4. **✅ Normal** - Healthy skin with no disease detected

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/AhsanAli-AI/skin_disease_classifier.git
cd skin_disease_classifier/skin_disease_classifier
```

### Step 2: Create Virtual Environment

```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** If you have GPU support (CUDA), install PyTorch with GPU support:
```bash
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu118
```

For CPU-only:
```bash
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
```

### Step 4: Download Pre-trained Model

Place your trained model file at:
```
models/best_model.pth
```

If you don't have a pre-trained model, train one first (see Training section).

---

## 📁 Project Structure

```
skin_disease_classifier/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── src/                      # Source code directory
│   ├── dataset.py           # Dataset utilities and constants
│   ├── model.py             # Model architecture and loading
│   └── train.py             # Training script
│
├── models/                   # Trained model storage
│   └── best_model.pth       # Pre-trained ResNet50 model
│
├── data/                     # Training data directory
│   ├── train/               # Training images
│   ├── val/                 # Validation images
│   └── test/                # Test images
│
├── results/                  # Results and outputs
│   ├── metrics.json         # Training metrics
│   └── predictions/         # Prediction results
│
└── test_images/             # Sample images for testing
```

---

## 🎯 Usage

### Running the Web App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Single Image Prediction

1. Click on the **"🔍 Single Image Predict"** tab
2. Upload an image (JPG, PNG, JPEG, or BMP)
3. The model will analyze and display:
   - Predicted disease classification
   - Confidence percentage
   - Disease description and symptoms
   - Probability distribution chart
   - Recommended actions

### Batch Processing

1. Click on the **"📂 Batch Predict (Multiple Images)"** tab
2. Select multiple images (hold Ctrl and click multiple files)
3. View results in:
   - **Results Summary** table
   - **Image Grid** with predictions
4. Download results as CSV file

### Settings

- **Unknown Threshold**: Adjust this slider to control sensitivity
  - Lower value: More likely to classify as a disease
  - Higher value: More likely to mark as "Unknown"

---

## 🧠 Model Details

### Architecture
- **Base Model**: ResNet50 (pre-trained on ImageNet)
- **Transfer Learning**: Fine-tuned on skin disease dataset
- **Input Size**: 224 × 224 pixels (RGB)
- **Output Classes**: 4 (Chickenpox, Measles, Monkeypox, Normal)
- **Framework**: PyTorch

### Normalization
- **Mean**: ImageNet standard (0.485, 0.456, 0.406)
- **Std Dev**: ImageNet standard (0.229, 0.224, 0.225)

### Training Details
- **Optimizer**: Adam
- **Loss Function**: Cross-Entropy Loss
- **Batch Size**: 32
- **Learning Rate**: 0.001
- **Epochs**: 50
- **Data Split**: 70% train, 15% validation, 15% test

---

## 📦 Requirements

All dependencies are listed in `requirements.txt`:

```
torch==2.9.0
torchvision==0.24.0
numpy>=2.3.0
matplotlib>=3.10.0
seaborn>=0.13.2
scikit-learn>=1.7.0
Pillow>=11.0.0
tqdm>=4.67.0
pandas>=3.0.0
opencv-python>=4.12.0
streamlit>=1.20.0
kaggle>=1.8.0
```

Install them with:
```bash
pip install -r requirements.txt
```

---

## 🔧 Training the Model

If you want to train your own model:

```bash
python src/train.py
```

The script will:
1. Load and preprocess the dataset
2. Train ResNet50 with transfer learning
3. Validate on the validation set
4. Save the best model to `models/best_model.pth`
5. Generate training metrics and plots

**Note:** You need to prepare your dataset in the `data/` directory with subdirectories for each class.

---

## 🐛 Troubleshooting

### ModuleNotFoundError: No module named 'torch'

**Solution:**
```bash
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
```

### Model not found error

**Solution:** Make sure `models/best_model.pth` exists. Either:
- Download the pre-trained model from releases
- Train a new model using `python src/train.py`

### App runs slowly

**Possible causes:**
- Using CPU instead of GPU (expected to be slower)
- Large image resolution (app resizes to 224×224 automatically)
- Multiple heavy operations in batch mode

**Solution:** 
- Install CUDA and PyTorch with GPU support if you have an NVIDIA GPU
- Reduce batch size if processing many images

### Permission denied errors

**Solution:** Ensure you're running from the correct directory and have write permissions:
```bash
cd skin_disease_classifier/skin_disease_classifier
streamlit run app.py
```

### Image not loading

**Solution:** 
- Ensure image format is JPG, PNG, JPEG, or BMP
- Check that image file is not corrupted
- Try uploading a different image

---

## ⚠️ Disclaimer

**IMPORTANT:** This tool is for **educational purposes only**. It is **NOT** a medical device and should **NOT** be used for actual medical diagnosis.

- Always consult a qualified dermatologist for any skin condition diagnosis
- This model has limitations and may make incorrect predictions
- Do not use this for self-diagnosis or treatment decisions
- Results should be verified by medical professionals
- The developers are not responsible for any misuse or harm caused

---

## 📊 Dataset Information

The model was trained on a curated dataset of skin disease images:

- **Total Images**: [Number of images in your dataset]
- **Classes**: 4 (Chickenpox, Measles, Monkeypox, Normal)
- **Image Format**: JPEG, PNG
- **Resolution**: Various (all resized to 224×224 for training)
- **Source**: [Specify your data source: Kaggle, medical databases, etc.]

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Make your changes
4. Commit your changes (`git commit -m 'Add improvement'`)
5. Push to the branch (`git push origin feature/improvement`)
6. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👨‍💻 Author

**Ahsan Ali**
- GitHub: [@AhsanAli-AI](https://github.com/AhsanAli-AI)
- Email: [Your Email]

---

## 🔗 Resources

- **PyTorch Documentation**: https://pytorch.org/docs/stable/index.html
- **Streamlit Documentation**: https://docs.streamlit.io/
- **ResNet Paper**: https://arxiv.org/abs/1512.03385
- **Transfer Learning**: https://cs231n.github.io/transfer-learning/

---

## 📞 Support

For issues, questions, or suggestions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Open an issue on GitHub
3. Contact: [Your contact information]

---

## 🎓 Educational Use

This project demonstrates:
- Deep Learning with PyTorch
- Transfer Learning techniques
- Web application development with Streamlit
- Image classification pipelines
- Model evaluation and metrics
- UI/UX design for ML applications

---

**Last Updated**: January 2027

**Status**: Active Development

**Version**: 1.0.0
