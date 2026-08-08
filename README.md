# 🌊 Underwater Object Detection

A paper-accurate implementation comparing **R-CNN**, **Fast R-CNN**, and **Faster R-CNN** architectures for detecting underwater objects in real-world video data.

## 📋 Project Overview

This project implements three landmark object detection models according to their original papers:
- **R-CNN** (Girshick et al., CVPR 2014)
- **Fast R-CNN** (Girshick, ICCV 2015)
- **Faster R-CNN** (Ren et al., NeurIPS 2015)

Each model is trained on a curated dataset of underwater videos containing 5 object classes: fish, humans, ships, submarines, and wrecked ships.

### Team
- Sarayu Narayanan (231IT064)
- Lavanya Rathi (231IT034)
- Siddhi Sameer Dhawale (231IT072)

---

## 🎯 Problem Statement

Underwater object detection is challenging due to:
- **Poor lighting conditions** and color distortion
- **Turbidity** affecting visibility
- **Limited annotated datasets** for training
- **Need for real-time detection** in marine research and autonomous systems

This project addresses these challenges by implementing state-of-the-art detection algorithms and demonstrating their effectiveness on underwater footage.

---

## 🏗️ Architecture Comparison

| Aspect | R-CNN | Fast R-CNN | Faster R-CNN |
|--------|-------|-----------|-------------|
| **Region Proposals** | Selective Search (~200/img) | Selective Search (~200/img) | RPN (on shared feature map) |
| **Feature Extraction** | Per-crop VGG16 (independent) | Whole image VGG16 + ROI Pooling | ResNet50 + FPN + ROI Pooling |
| **Classification** | Linear SVM (per class) | Softmax (joint) | Softmax (joint) |
| **Bbox Regression** | Ridge regression (per class) | FC head (joint) | FC head (joint) |
| **Speed** | Slow (45 sec/image) | Faster (2 sec/image) | Real-time (0.2 sec/image) |

---

## 📦 Dataset

**Source:** Underwater Object Detection Dataset from Kaggle (jayasimmad)

### Dataset Breakdown:
- **Fish:** 88 videos
- **Humans:** 10 videos
- **Ships:** 10 videos
- **Submarines:** 5 videos
- **Wrecked Ships:** 10 videos

**Total Frames Extracted:** ~3,776 images (after frame skipping)

**Data Split:**
- Training: 600 images (80%)
- Testing: 150 images (20%)

---

## 🚀 How to Run

### Step 1: Install Dependencies

```bash
pip install kagglehub torchvision torch opencv-python-headless matplotlib numpy scikit-learn selectivesearch
```

### Step 2: Download Dataset

```python
import kagglehub

path = kagglehub.dataset_download('jayasimmad/underwater-object-detection')
print(f'Dataset path: {path}')
```

### Step 3: Extract Frames from Videos

The notebook extracts frames at intervals (every 30th frame) to reduce dataset size while maintaining temporal diversity.

### Step 4: Data Augmentation

Applied augmentations:
- Random horizontal and vertical flips
- Random rotation (±15°)
- Brightness/contrast adjustments

### Step 5: Image Normalization & Resizing

- Resized all images to **416×416** for consistency
- Normalized using ImageNet mean and std

### Step 6: Auto-Generate Annotations

Uses a COCO-pretrained Faster R-CNN model to automatically annotate images with bounding boxes and labels.

### Step 7: Train/Test Split

Randomly splits data into training (80%) and testing (20%) sets.

### Step 8: Train Models

Execute model-specific training cells:
- **R-CNN Training:** Selective Search → Feature Extraction → SVM + Bbox Regression
- **Fast R-CNN Training:** Shared CNN features + Joint SVM/Regressor
- **Faster R-CNN Training:** RPN-based end-to-end learning

---

## 🔧 Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| `torch` | Latest | Deep learning framework |
| `torchvision` | Latest | Computer vision models & transforms |
| `opencv-python-headless` | Latest | Video processing & image I/O |
| `numpy` | Latest | Numerical operations |
| `scikit-learn` | Latest | SVM, Ridge regression, preprocessing |
| `selectivesearch` | Latest | Region proposal generation (R-CNN) |
| `kagglehub` | Latest | Dataset download |
| `matplotlib` | Latest | Visualization |

### Hardware Requirements:
- **GPU:** NVIDIA GPU with CUDA support (recommended for training)
- **RAM:** Minimum 8GB (16GB recommended)
- **Storage:** ~5GB for dataset and models

---

## 📊 Results

### Training Metrics:
- **Total Training Samples:** 2,179
- **Positive Samples (Objects):** 227
- **Negative Samples (Background):** 1,952

### Model Performance:
The notebook demonstrates:
1. **R-CNN Performance:** High accuracy but slow inference
2. **Fast R-CNN Performance:** Balanced speed and accuracy
3. **Faster R-CNN Performance:** Real-time detection with RPN

### Key Observations:
- Selective Search generates robust region proposals
- Feature extraction quality critical for SVM-based models
- End-to-end training (Faster R-CNN) enables better optimization
- Transfer learning from COCO provides strong initialization

---

## 📁 Project Structure

```
Underwater_Object_Detection/
├── README.md                          # This file
├── Underwater_Object_Detection.ipynb   # Main notebook
├── extracted_frames/                  # Raw frames from videos
│   ├── fish/
│   ├── human/
│   ├── ship/
│   ├── submarines/
│   └── wrecked_ships/
├── augmented_frames/                  # Data-augmented images
├── processed_frames/                  # Normalized & resized images
├── annotations/                       # Auto-generated XML annotations
├── dataset/
│   ├── train/
│   │   ├── images/
│   │   └── annotations/
│   └── test/
│       ├── images/
│       └── annotations/
└── models/                            # Trained model checkpoints
    ├── rcnn_model.pkl
    ├── fastrcnn_model.pkl
    └── fasterrcnn_model.pth
```

---

## 🎓 Reference Papers

1. **R-CNN:** Girshick, R., Donahue, J., Darrell, T., & Malik, J. (2014). *Rich feature hierarchies for accurate object detection and semantic segmentation*. CVPR 2014.
   
2. **Fast R-CNN:** Girshick, R. (2015). *Fast R-CNN*. ICCV 2015.
   
3. **Faster R-CNN:** Ren, S., He, K., Sun, J., & Zhang, X. (2015). *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*. NeurIPS 2015.

---

## 💡 Key Implementation Details

### R-CNN Pipeline:
1. Generate ~200 region proposals using Selective Search
2. Warp each proposal to 227×227
3. Extract 4096-D features using VGG16
4. Train binary Linear SVM per class
5. Train class-specific bounding box regressor

### Fast R-CNN Improvements:
- Process entire image once → extract features
- Use ROI Pooling to align proposals with feature maps
- Joint training of classifier and regressor

### Faster R-CNN Advances:
- Replace Selective Search with learnable RPN
- End-to-end training with shared backbones
- Feature Pyramid Network (FPN) for multi-scale detection

---

## 📝 Usage Notes

- The notebook is designed to run on **Google Colab** with GPU acceleration
- Adjust `MAX_TRAIN_IMGS` and `MAX_PROPOSALS` for different hardware configurations
- Training time varies based on GPU availability (15-20 minutes on T4 GPU)
- Use the provided frame extraction and augmentation to preprocess custom datasets

---

## 🤝 Contributing

To contribute improvements:
1. Test on diverse underwater footage
2. Optimize hyperparameters for faster convergence
3. Implement additional evaluation metrics (mAP, per-class recall)
4. Add visualization utilities for detections

---

## 📄 License

This project is provided for educational purposes.

---

## 📧 Contact

For questions or suggestions, please reach out to the team members listed above.

---

**Last Updated:** August 8, 2026
