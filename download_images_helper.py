"""
Helper script to download product images from URLs
Ensures all images are available for the enhanced ML pipeline
"""

import pandas as pd
import os
import json
import requests
from tqdm import tqdm
import logging
from pathlib import Path
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def download_image(url: str, save_path: str, timeout: int = 10) -> bool:
    """Download a single image from URL"""
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()
        
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except Exception as e:
        logger.debug(f"Failed to download {url}: {e}")
        return False


def download_images_from_csv(config_path: str):
    """Download all images from train and test datasets"""
    
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    dataset_path = config['dataset_path']
    image_save_path = config['image_download_path']
    
    # Create directory
    os.makedirs(image_save_path, exist_ok=True)
    
    # Load datasets
    logger.info("Loading datasets...")
    train_df = pd.read_csv(f"{dataset_path}/train.csv")
    test_df = pd.read_csv(f"{dataset_path}/test.csv")
    
    # Combine for downloading
    all_data = pd.concat([train_df, test_df], ignore_index=True)
    logger.info(f"Total samples to process: {len(all_data)}")
    
    # Check if image_url column exists
    if 'image_url' not in all_data.columns:
        logger.error("'image_url' column not found in dataset!")
        logger.info("Available columns: " + ", ".join(all_data.columns))
        return
    
    # Download images
    downloaded = 0
    skipped = 0
    failed = 0
    
    for idx, row in tqdm(all_data.iterrows(), total=len(all_data), desc="Downloading images"):
        sample_id = row['sample_id']
        image_url = row.get('image_url', None)
        
        if pd.isna(image_url) or not image_url:
            skipped += 1
            continue
        
        # Try different extensions
        existing_file = None
        for ext in ['.jpg', '.png', '.jpeg', '.webp']:
            check_path = os.path.join(image_save_path, f"{sample_id}{ext}")
            if os.path.exists(check_path):
                existing_file = check_path
                break
        
        if existing_file:
            skipped += 1
            continue
        
        # Determine extension from URL
        url_lower = image_url.lower()
        if '.png' in url_lower:
            ext = '.png'
        elif '.jpeg' in url_lower or '.jpg' in url_lower:
            ext = '.jpg'
        elif '.webp' in url_lower:
            ext = '.webp'
        else:
            ext = '.jpg'  # Default
        
        save_path = os.path.join(image_save_path, f"{sample_id}{ext}")
        
        # Download
        if download_image(image_url, save_path):
            downloaded += 1
        else:
            failed += 1
        
        # Rate limiting
        if downloaded % 50 == 0:
            time.sleep(0.5)
    
    # Summary
    logger.info("\n=== DOWNLOAD SUMMARY ===")
    logger.info(f"✓ Downloaded: {downloaded}")
    logger.info(f"⊘ Skipped (already exists): {skipped}")
    logger.info(f"✗ Failed: {failed}")
    logger.info(f"📁 Image directory: {image_save_path}")
    
    # Verify
    total_images = len([f for f in os.listdir(image_save_path) 
                       if f.endswith(('.jpg', '.png', '.jpeg', '.webp'))])
    logger.info(f"🖼️  Total images in directory: {total_images}")


def verify_images(config_path: str):
    """Verify that images exist for all samples"""
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    dataset_path = config['dataset_path']
    image_save_path = config['image_download_path']
    
    train_df = pd.read_csv(f"{dataset_path}/train.csv")
    test_df = pd.read_csv(f"{dataset_path}/test.csv")
    all_data = pd.concat([train_df, test_df], ignore_index=True)
    
    missing = []
    found = 0
    
    for idx, row in all_data.iterrows():
        sample_id = row['sample_id']
        
        # Check if any image exists
        image_found = False
        for ext in ['.jpg', '.png', '.jpeg', '.webp']:
            check_path = os.path.join(image_save_path, f"{sample_id}{ext}")
            if os.path.exists(check_path):
                image_found = True
                found += 1
                break
        
        if not image_found:
            missing.append(sample_id)
    
    logger.info("\n=== IMAGE VERIFICATION ===")
    logger.info(f"✓ Images found: {found}/{len(all_data)}")
    logger.info(f"✗ Images missing: {len(missing)}/{len(all_data)}")
    
    if missing:
        logger.warning(f"Missing sample IDs: {missing[:10]}..." if len(missing) > 10 else f"Missing: {missing}")
    else:
        logger.info("🎉 All images available!")


if __name__ == "__main__":
    config_path = "config.json"
    
    print("\n" + "="*50)
    print("IMAGE DOWNLOAD HELPER")
    print("="*50)
    print("\n1. Download images")
    print("2. Verify images")
    print("3. Both (download + verify)")
    
    choice = input("\nSelect option (1/2/3): ").strip()
    
    if choice == "1":
        download_images_from_csv(config_path)
    elif choice == "2":
        verify_images(config_path)
    elif choice == "3":
        download_images_from_csv(config_path)
        verify_images(config_path)
    else:
        print("Invalid choice!")
