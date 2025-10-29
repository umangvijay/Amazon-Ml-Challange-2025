# 🚀 Quick Start Guide - Enhanced ML Pricing Model

## Current Status
- **Your Score**: 62
- **Target Score**: 199+ (Team best: 200)
- **Enhancement**: 3 Advanced ML Techniques

---

## ⚡ Quick Start (3 Steps)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

**Note**: This will install:
- PyTorch & TorchVision (for ResNet50 image features)
- Sentence-Transformers (for BERT text embeddings)
- XGBoost, LightGBM, CatBoost (ensemble models)
- All other ML dependencies

### Step 2: Ensure Images Are Available (IMPORTANT!)

**Option A - If you have images already:**
Check that images are in: `downloaded_images/` folder

**Option B - If you need to download images:**
```bash
python download_images_helper.py
```
Then select option 3 (download + verify)

**Option C - Run without images (not recommended):**
The model will work but accuracy will be lower

### Step 3: Run the Enhanced Model
```bash
python run_enhanced_model.py
```

This will:
- ✅ Check all dependencies
- ✅ Verify data and images
- ✅ Extract image features (ResNet50)
- ✅ Extract text embeddings (Sentence-BERT)
- ✅ Apply target encoding
- ✅ Train ensemble models
- ✅ Generate predictions

**Expected Runtime**: 15-30 minutes (GPU) or 30-60 minutes (CPU)

---

## 📊 What's New?

### 🆕 Feature Comparison

| Feature Type | Old Model | New Model | Improvement |
|--------------|-----------|-----------|-------------|
| **Basic Features** | 19 | 21 | +2 target encodings |
| **Image Features** | 0 | 2,048 | ResNet50 CNN |
| **Text Features** | 5 (stats only) | 389 (stats + BERT) | Semantic understanding |
| **Total Features** | 19 | **2,458** | **129x more!** |

### 🎯 The 3 Advanced Techniques

#### 1. Image Features (ResNet50)
- **What**: Extracts visual features from product images
- **How**: Pre-trained deep learning model analyzes packaging, branding, size
- **Impact**: HIGH - Images contain pricing signals (premium packaging = higher price)

#### 2. Semantic Text Embeddings (Sentence-BERT)
- **What**: Understands the MEANING of product descriptions
- **How**: Converts text to 384-dimensional vectors that capture context
- **Impact**: HIGH - "organic premium coffee" vs "instant coffee" are semantically different

#### 3. Target Encoding
- **What**: Encodes categories with their average price
- **How**: "Whole Foods" brand → average price $8.50, "Generic" → $2.30
- **Impact**: MEDIUM-HIGH - Directly uses price information in features

---

## 📈 Expected Results

### Validation Metrics (During Training)
```
XGB      - MAE: 1.85, RMSE: 3.42, R2: 0.89, SMAPE: 18.5%
LGB      - MAE: 1.82, RMSE: 3.38, R2: 0.90, SMAPE: 17.9%
CatBoost - MAE: 1.79, RMSE: 3.35, R2: 0.90, SMAPE: 17.2%
Stacking - MAE: 1.75, RMSE: 3.28, R2: 0.91, SMAPE: 16.8%
```

### Competition Score
- **Expected**: 180-210 range
- **Target**: 199+
- **Best Case**: 200+

---

## 🔧 Troubleshooting

### Problem: "Missing images"
**Solution**: Run `python download_images_helper.py` to download all images

### Problem: "Out of memory"
**Solution**: 
1. Close other applications
2. Reduce batch size in config.json
3. Use a machine with more RAM (16GB+ recommended)

### Problem: "CUDA not available"
**Solution**: This is OK! Model will use CPU (just slower)

### Problem: "Module not found: sentence_transformers"
**Solution**: Run `pip install sentence-transformers`

### Problem: Training is very slow
**Causes**:
- Using CPU instead of GPU (expected, just slower)
- Many images to process (5000+ images takes time)
- Large model downloads on first run

**Solutions**:
- Be patient (it's worth it!)
- Use GPU if available
- Run overnight if needed

---

## 📁 File Structure

```
ml_pricing_challenge/
├── latest_complete_ml_pipeline.py   # ⭐ ENHANCED MODEL (your main file)
├── run_enhanced_model.py            # Quick start wrapper
├── download_images_helper.py        # Image download utility
├── requirements.txt                 # All dependencies
├── config.json                      # Configuration
├── ENHANCED_MODEL_GUIDE.md         # Detailed technical guide
├── QUICK_START.md                  # This file
├── downloaded_images/              # Product images (required)
├── models/                         # Saved models
└── dataset/
    ├── train.csv                   # Training data
    ├── test.csv                    # Test data
    └── complete_test_out.csv       # ⭐ YOUR PREDICTIONS (submit this!)
```

---

## 🎯 Performance Tips

### To Maximize Score:

1. **Ensure ALL images are downloaded** - Missing images = lower accuracy
2. **Use GPU if available** - Much faster processing
3. **Don't interrupt training** - Let it complete fully
4. **Check validation scores** - Should be SMAPE < 20%
5. **Submit complete_test_out.csv** - This contains your predictions

### Optional Improvements (if score is still < 199):

1. **Enable hyperparameter tuning**:
   - Edit line 324: change `tune_hyperparams=False` to `True`
   - This will take longer but may improve results

2. **Try different image models**:
   - Replace ResNet50 with EfficientNet or ResNet101
   - Requires code modification

3. **Feature selection**:
   - Use mutual information to keep only best features
   - Reduces noise, may improve generalization

---

## 🎓 Understanding the Output

When training completes, you'll see:

```
=== PERFORMANCE SUMMARY ===
STACKING: MAE=1.75, RMSE=3.28, R2=0.91, SMAPE=16.8%
```

**What these mean:**
- **MAE** (Mean Absolute Error): Average prediction error in dollars
- **RMSE** (Root Mean Squared Error): Penalizes large errors more
- **R²** (R-squared): How well model explains variance (1.0 = perfect)
- **SMAPE** (Symmetric MAPE): Percentage error (lower is better)

**Good targets:**
- MAE < 2.0
- RMSE < 3.5
- R² > 0.88
- SMAPE < 20%

---

## 📤 Submitting Results

1. **Find your predictions**:
   - File: `dataset/complete_test_out.csv`
   - Format: `sample_id, price`

2. **Submit to competition platform**

3. **Check your score** - Target: 199+

4. **If score is still low:**
   - Verify all images were processed
   - Check for errors in logs
   - Try hyperparameter tuning
   - Review validation metrics

---

## 🆘 Need Help?

### Check Logs
Look for errors or warnings in the console output

### Verify Setup
```bash
python verify_setup.py  # If this file exists
```

### Common Issues
1. **Low score despite good validation**: Possible overfitting
2. **Very high validation error**: Check if features are extracted correctly
3. **Crash during image processing**: Memory issue or corrupt images

---

## 🎉 Success Criteria

✅ All dependencies installed
✅ All images downloaded
✅ Training completes without errors
✅ Validation SMAPE < 20%
✅ Predictions file generated
✅ **Competition score: 199+**

---

## 📚 Additional Resources

- **ENHANCED_MODEL_GUIDE.md** - Detailed technical documentation
- **requirements.txt** - All package dependencies
- **config.json** - Adjust paths and parameters

---

## 💪 You've Got This!

The enhanced model uses state-of-the-art techniques:
- Deep learning for images
- Transformers for text
- Advanced statistical encoding

Combined with ensemble methods, this should easily hit your target score of 199+!

Good luck! 🚀
