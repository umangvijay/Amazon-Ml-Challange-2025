"""
Quick Start Script for Enhanced ML Pricing Model
Runs the complete pipeline with all advanced features
"""

import os
import sys
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'torch', 'torchvision', 
        'sentence_transformers', 'xgboost', 'lightgbm', 'catboost',
        'PIL', 'tqdm'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    return missing


def check_images(config):
    """Check if images are available"""
    image_dir = config['image_download_path']
    
    if not os.path.exists(image_dir):
        return False, "Image directory not found"
    
    image_files = [f for f in os.listdir(image_dir) 
                  if f.endswith(('.jpg', '.png', '.jpeg', '.webp'))]
    
    if len(image_files) == 0:
        return False, "No images found in directory"
    
    return True, f"Found {len(image_files)} images"


def check_data(config):
    """Check if dataset files exist"""
    dataset_path = config['dataset_path']
    
    train_file = os.path.join(dataset_path, 'train.csv')
    test_file = os.path.join(dataset_path, 'test.csv')
    
    if not os.path.exists(train_file):
        return False, f"Train file not found: {train_file}"
    
    if not os.path.exists(test_file):
        return False, f"Test file not found: {test_file}"
    
    return True, "Dataset files found"


def main():
    """Main execution function"""
    
    print("\n" + "="*70)
    print("🚀 ENHANCED ML PRICING MODEL - ADVANCED FEATURES")
    print("="*70)
    print("\nThis model uses:")
    print("  1. 🖼️  Image Features (ResNet50)")
    print("  2. 📝 Semantic Text Embeddings (Sentence-BERT)")
    print("  3. 🎯 Target Encoding (Statistical)")
    print("\nTarget Score: 199+ (Current team best: 200)")
    print("="*70 + "\n")
    
    # Load config
    config_path = "config.json"
    
    if not os.path.exists(config_path):
        logger.error(f"❌ Config file not found: {config_path}")
        return
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Pre-flight checks
    logger.info("Running pre-flight checks...")
    
    # 1. Check dependencies
    logger.info("\n[1/3] Checking dependencies...")
    missing = check_dependencies()
    if missing:
        logger.error(f"❌ Missing packages: {', '.join(missing)}")
        logger.info("Install with: pip install -r requirements.txt")
        return
    else:
        logger.info("✓ All dependencies installed")
    
    # 2. Check dataset
    logger.info("\n[2/3] Checking dataset...")
    data_ok, data_msg = check_data(config)
    if not data_ok:
        logger.error(f"❌ {data_msg}")
        return
    else:
        logger.info(f"✓ {data_msg}")
    
    # 3. Check images
    logger.info("\n[3/3] Checking images...")
    images_ok, images_msg = check_images(config)
    if not images_ok:
        logger.warning(f"⚠️  {images_msg}")
        logger.warning("Images are recommended for best performance!")
        logger.info("Run 'python download_images_helper.py' to download images")
        
        proceed = input("\nProceed without images? (y/n): ").strip().lower()
        if proceed != 'y':
            logger.info("Exiting. Please download images first.")
            return
    else:
        logger.info(f"✓ {images_msg}")
    
    # Ready to run
    logger.info("\n" + "="*70)
    logger.info("✓ All checks passed! Starting training...")
    logger.info("="*70 + "\n")
    
    # Import and run the main pipeline
    try:
        from latest_complete_ml_pipeline import main as run_pipeline
        run_pipeline()
    except Exception as e:
        logger.error(f"❌ Error running pipeline: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Success message
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print("\n📊 Check the output:")
    print(f"  - Predictions: {config['dataset_path']}/complete_test_out.csv")
    print(f"  - Model: {config['model_save_path']}/complete_best_model.pkl")
    print("\n💡 Next steps:")
    print("  1. Submit complete_test_out.csv to the competition")
    print("  2. Check your score (target: 199+)")
    print("  3. If needed, tune hyperparameters for further improvement")
    print("\n" + "="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Training interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
