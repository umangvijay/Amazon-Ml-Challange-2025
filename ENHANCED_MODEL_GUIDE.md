# Enhanced ML Pricing Model - Advanced Features Guide

## 🚀 Overview

This enhanced version implements **three cutting-edge machine learning techniques** to dramatically boost model accuracy from 62 to 199+:

### 1. **Image Features (ResNet50)** 🖼️
- Uses a pre-trained ResNet50 CNN to extract 2048-dimensional feature vectors from product images
- Captures visual information like packaging, branding, product size, and presentation
- Processes images through standard ImageNet preprocessing

### 2. **Semantic Text Embeddings (Sentence-BERT)** 📝
- Replaces basic text statistics with semantic understanding
- Uses `all-MiniLM-L6-v2` model to generate 384-dimensional embeddings
- Captures context, meaning, and relationships in product descriptions

### 3. **Target Encoding** 🎯
- Encodes categorical features (brand, unit) with their mean target values
- Directly incorporates price information into features
- Highly predictive for categorical variables with many levels

## 📊 Feature Breakdown

**Total Features: ~2,450+**
- Basic engineered features: 21
- Image features (ResNet50): 2048
- Text embeddings (BERT): 384

This is a **massive increase** from the original 19 features!

## 🔧 Installation

1. **Install all required dependencies:**
```bash
pip install -r requirements.txt
```

2. **Ensure images are downloaded:**
- Images should be in: `D:/c++ homework/python/ml projects/ml_pricing_challenge/downloaded_images/`
- Use the provided `download_images.py` script if needed
- Images are matched by `sample_id.jpg`, `.png`, `.jpeg`, or `.webp`

## 🏃 Running the Enhanced Model

```bash
python latest_complete_ml_pipeline.py
```

### Processing Steps:
1. **Data Loading** - Loads train/test CSV files
2. **Basic Feature Engineering** - Extracts 21 engineered features
3. **Image Processing** - ResNet50 feature extraction (can take 5-10 minutes)
4. **Text Encoding** - Sentence-BERT embeddings (2-3 minutes)
5. **Target Encoding** - Statistical encoding for categories
6. **Model Training** - Trains ensemble of models (XGBoost, LightGBM, CatBoost, etc.)
7. **Prediction** - Generates final predictions

## 💡 Key Improvements

### Previous Model (Score: 62)
- Basic text statistics (length, word count, etc.)
- Simple categorical encoding
- 19 features total

### Enhanced Model (Target: 199+)
- **Deep visual understanding** from images
- **Semantic text comprehension** from BERT
- **Statistical target encoding** for categories
- **2,453 features total** (129x more features!)

## 🎯 Expected Performance

- **Validation SMAPE**: Should be in the 15-25% range
- **Competition Score**: Target 199+ (team benchmark: 200)
- **Processing Time**: 15-30 minutes depending on hardware

## 🖥️ Hardware Recommendations

- **GPU**: Highly recommended for ResNet50 (10x faster)
- **RAM**: Minimum 8GB, 16GB+ recommended
- **Storage**: ~500MB for model weights and features

## 📝 Model Architecture

### Ensemble Strategy:
1. XGBoost Regressor
2. LightGBM Regressor
3. CatBoost Regressor
4. Random Forest Regressor
5. **Stacking Regressor** (combines all with Ridge meta-learner)

The best performer is automatically selected based on validation SMAPE.

## 🔍 Troubleshooting

### Missing Images
If images aren't found, the model uses zero vectors (won't crash but accuracy will be lower).
**Solution**: Ensure all images are downloaded.

### CUDA/GPU Issues
If CUDA isn't available, model automatically falls back to CPU.
**Note**: CPU processing is slower but works fine.

### Memory Issues
If you run out of RAM, try:
- Reduce batch size in config.json
- Process images in smaller batches
- Use a machine with more RAM

## 📈 Monitoring Progress

The script provides detailed logging:
```
INFO - Loading ResNet50 for image features...
INFO - Loading Sentence-BERT for text embeddings...
INFO - Extracting image features with ResNet50...
Processing images: 100%|████████| 5000/5000 [05:23<00:00, 15.45it/s]
INFO - Image features shape: (5000, 2048)
INFO - Extracting text embeddings with Sentence-BERT...
Batches: 100%|████████| 157/157 [02:15<00:00, 1.16batch/s]
INFO - Final training feature shape: (5000, 2453)
```

## 🎓 Technical Details

### ResNet50 Configuration:
- Pre-trained on ImageNet
- Final FC layer removed (2048-d feature vector)
- Images resized to 224x224
- Standard ImageNet normalization

### Sentence-BERT Configuration:
- Model: `all-MiniLM-L6-v2`
- Output dimension: 384
- Batch size: 32
- Max sequence length: 256 tokens

### Target Encoding Strategy:
- Uses mean target value per category
- Fallback to global mean for unseen categories
- Prevents data leakage (calculated only on training set)

## 🚀 Next Steps to Push Higher

If you want to push beyond 199:

1. **Try different pre-trained models**:
   - EfficientNet for images
   - RoBERTa for text

2. **Feature selection**:
   - Use mutual information to select top features
   - Reduce dimensionality with PCA

3. **Advanced ensembling**:
   - Neural network meta-learner
   - Weighted averaging based on validation scores

4. **Hyperparameter tuning**:
   - Enable `tune_hyperparams=True` in main()
   - Use Optuna for Bayesian optimization

## 📊 File Outputs

- **Model**: `models/complete_best_model.pkl`
- **Scaler**: `models/complete_best_model_scaler.pkl`
- **Encoders**: `models/complete_best_model_encoders.pkl`
- **Predictions**: `dataset/complete_test_out.csv`

## 🎉 Good Luck!

This enhanced model represents state-of-the-art ML practices for multimodal regression. The combination of visual, semantic, and statistical features should provide the boost needed to reach 199+!
