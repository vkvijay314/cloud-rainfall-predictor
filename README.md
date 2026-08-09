# ☁️ Rainfall Prediction from Cloud Images using CNN

A deep learning mini project that classifies cloud images into **5 categories** (4 rainfall levels + 1 negative class) using Convolutional Neural Networks (CNN) built with **PyTorch**.

## 📂 Project Structure

```
cloud_rainfall_predictor/
│
├── dataset/
│   ├── train/
│   │   ├── No_Rain/          # Clear sky / thin clouds
│   │   ├── Low_Rainfall/     # Light, scattered clouds
│   │   ├── Moderate_Rainfall/ # Grey, overcast clouds
│   │   ├── High_Rainfall/    # Dark, dense storm clouds
│   │   └── Not_A_Cloud/      # Non-cloud images (negative class)
│   └── val/
│       ├── No_Rain/
│       ├── Low_Rainfall/
│       ├── Moderate_Rainfall/
│       ├── High_Rainfall/
│       └── Not_A_Cloud/
│
├── models/                   # Saved trained models
│
├── generate_synthetic_data.py  # Generate synthetic cloud images for testing
├── add_negative_class.py     # Download negative class from Kaggle
├── train_cnn.py              # Train custom CNN model
├── predict.py                # Predict rainfall from a single image
├── evaluate.py               # Evaluate model performance
├── app.py                    # Streamlit web UI
├── requirements.txt          # Python dependencies
├── viva_guide.md             # Viva preparation guide
└── README.md                 # This file
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset (or add your own images)
```bash
python generate_synthetic_data.py
```
This creates ~400 synthetic cloud images across 4 rainfall categories for quick testing.

### 3. Train the Model

```bash
python train_cnn.py
```

### 4. Test Prediction
```bash
python predict.py --image path/to/cloud_image.jpg
```

### 5. Launch Web UI (Optional)
```bash
streamlit run app.py
```

## 📊 Classification Categories

| Category | Description | Characteristics |
|----------|-------------|----------------------|
| No Rain | Clear/partly cloudy | Blue sky, thin white clouds |
| Low Rainfall | Light drizzle | Scattered light grey clouds |
| Moderate Rainfall | Steady rain | Overcast grey sky |
| High Rainfall | Heavy downpour | Dark, dense cumulonimbus |
| Not A Cloud | Non-cloud image | Buildings, forests, objects, etc. |

## 🧠 Model Architecture

### Custom CNN
- 3 × (Conv2D → BatchNorm → ReLU → MaxPool2D)
- Dropout (0.5) for regularization
- Dense layers with Softmax output (5 classes)
- Input: 128×128 RGB images

## 📈 Dataset Tips

For best results with real images:
1. Collect **50-100 images per class** minimum
2. Use Google Images, Flickr, or weather camera feeds
3. Ensure variety in lighting, angle, and cloud types
4. Split: 80% training, 20% validation

## 📝 Key Terms for Viva

- **CNN**: Neural network specialized for image processing
- **PyTorch**: Open-source deep learning framework by Meta
- **Feature Extraction**: Automatic learning of visual patterns
- **Softmax**: Converts outputs to probabilities
- **Negative Class**: Non-target images used to improve robustness
- **Overfitting**: Model memorizes training data instead of learning patterns
- **Data Augmentation**: Artificially increasing dataset size

See `viva_guide.md` for detailed viva preparation.
