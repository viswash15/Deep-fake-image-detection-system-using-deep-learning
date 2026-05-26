# Deepfake Image Detection System

A deep learning project that detects whether a face image is **real or AI-generated (deepfake)**, by training and comparing three different models — a custom CNN built from scratch, ResNet50, and EfficientNetB0.

---

## What This Project Does

Deepfake images are getting increasingly hard to spot with the naked eye. This project tackles that problem using computer vision and transfer learning. Given a face image, the system predicts whether it's genuine or a deepfake.

Three models are trained and evaluated side-by-side so you can see how a simple custom CNN stacks up against heavy pretrained networks like ResNet50 and EfficientNetB0.

---

## Models Used

| Model | Type | Parameters |
|---|---|---|
| Custom CNN | Built from scratch | ~2M |
| ResNet50 | Transfer Learning (ImageNet) | ~25M |
| EfficientNetB0 | Transfer Learning (ImageNet) | ~5M |

The transfer learning models use a two-phase strategy — first train only the classification head, then fine-tune the top layers of the base model at a lower learning rate.

---

## Project Structure

```
├── Deepfake_DetectionOG.ipynb   # Main notebook (run this)
├── saved_models/                # Best model checkpoints saved here
├── plots/                       # Training curves, confusion matrices, comparison charts
└── deepfake_dataset/            # Dataset folder (real/ and fake/ subfolders)
```

---

## How to Run

### Option 1 — Google Colab (Recommended)

1. Open the notebook in [Google Colab](https://colab.research.google.com/)
2. Go to `Runtime → Change runtime type → GPU (T4)`
3. Run all cells from top to bottom

No setup needed — dependencies are handled in the first cell.

### Option 2 — Local Machine

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/deepfake-detection.git
cd deepfake-detection

# Install dependencies
pip install tensorflow scikit-learn matplotlib pillow

# Launch the notebook
jupyter notebook Deepfake_DetectionOG.ipynb
```

---

## Dataset

The notebook works in two ways:

- **No dataset?** It auto-generates synthetic placeholder images so you can run the full pipeline and see how everything works end to end.
- **Real dataset:** Recommended — [140K Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) on Kaggle. Instructions to download it are included as commented code inside the notebook.

To use your own dataset, just set these two paths in the config:
```python
CFG.REAL_DIR = 'path/to/real/images'
CFG.FAKE_DIR = 'path/to/fake/images'
```

---

## Pipeline Overview

```
Images → Resize (224×224) → Normalize
       → Augmentation (flip, brightness, contrast)  [train only]
       → Batch → Train → Evaluate → Compare
```

**Data split:** 70% train / 15% validation / 15% test (stratified)

**Augmentations used:** horizontal flip, vertical flip, random brightness, random contrast, random saturation

---

## Evaluation

Each model is evaluated on the test set with:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

A bar chart comparing all three models across these metrics is generated at the end.

---

## Tech Stack

- Python 3.x
- TensorFlow / Keras
- scikit-learn
- NumPy
- Matplotlib
- Pillow

---

## Key Concepts Covered

- Binary image classification
- Custom CNN architecture with batch normalization and dropout
- Transfer learning with frozen base models
- Fine-tuning (unfreezing top layers)
- Data augmentation with `tf.data`
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- Evaluation metrics for imbalanced classification

---

## Results

> Train on your own dataset and update this section with your actual numbers.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Custom CNN | — | — | — | — |
| ResNet50 | — | — | — | — |
| EfficientNetB0 | — | — | — | — |

---

## Future Improvements

- Add video frame-by-frame detection
- Try Vision Transformer (ViT) as a fourth model
- Build a simple web interface using Gradio or Streamlit
- Experiment with FaceForensics++ dataset for better generalization
