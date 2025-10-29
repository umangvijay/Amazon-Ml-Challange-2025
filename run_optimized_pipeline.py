#!/usr/bin/env python3
"""
Optimized ML Pricing Pipeline Runner
Demonstrates different performance modes for speed/accuracy tradeoffs

Usage Examples:
    # Fast mode (2-3x faster, good accuracy)
    python run_optimized_pipeline.py --mode fast
    
    # Balanced mode (default, good speed/accuracy tradeoff)  
    python run_optimized_pipeline.py --mode balanced
    
    # Accurate mode (slower, maximum accuracy)
    python run_optimized_pipeline.py --mode accurate --deep-features
    
    # Fast mode with deep features (for comparison)
    python run_optimized_pipeline.py --mode fast --deep-features
"""

import argparse
import sys
import os
import time

# Add the current directory to path so we can import our module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_pipeline(performance_mode='balanced', use_deep_features=False, tune_hyperparams=False):
    """Run the optimized ML pipeline with specified parameters"""
    
    print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                      OPTIMIZED ML PRICING PIPELINE                          ║
║                         Performance Mode: {performance_mode.upper():>10}                          ║
║                         Deep Features: {('✓' if use_deep_features else '✗'):>13}                          ║
║                         Hyperparameter Tuning: {('✓' if tune_hyperparams else '✗'):>5}                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
    
    # Import and run the optimized pipeline
    try:
        from latest_complete_ml_pipeline import CompletePricingModel
        import json
        import pandas as pd
        import numpy as np
        import logging
        
        # Setup logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        logger = logging.getLogger(__name__)
        
        # Load config
        config_path = "config.json"
        if not os.path.exists(config_path):
            logger.error(f"Config file not found: {config_path}")
            logger.info("Please ensure config.json exists in the current directory")
            return
        
        with open(config_path) as f:
            config = json.load(f)
        
        # Initialize model with specified performance mode
        start_time = time.time()
        model = CompletePricingModel(
            config_path, 
            use_deep_features=use_deep_features,
            performance_mode=performance_mode
        )
        
        # Load data
        logger.info("Loading data...")
        train_df = pd.read_csv(f"{config['dataset_path']}/train.csv")
        test_df = pd.read_csv(f"{config['dataset_path']}/test.csv")
        logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

        # Extract features
        logger.info("Extracting basic features...")
        train_processed = model.extract_features(train_df, is_train=True)
        test_processed = model.extract_features(test_df, is_train=False)

        # Extract advanced features based on mode
        logger.info(f"\n=== EXTRACTING FEATURES ({performance_mode.upper()} MODE) ===")
        
        if use_deep_features:
            # Image features
            logger.info("Extracting image features...")
            train_image_features = model.extract_image_features(train_processed)
            test_image_features = model.extract_image_features(test_processed)
            
            # Apply PCA to reduce dimensionality
            train_image_features = model.image_pca.fit_transform(train_image_features)
            test_image_features = model.image_pca.transform(test_image_features)
            
            # Text embeddings
            logger.info("Extracting text embeddings...")
            train_text_embeddings = model.extract_text_embeddings(train_processed)
            test_text_embeddings = model.extract_text_embeddings(test_processed)
            
            # Apply dimensionality reduction
            train_text_embeddings = model.text_pca.fit_transform(train_text_embeddings)
            test_text_embeddings = model.text_pca.transform(test_text_embeddings)
        else:
            logger.info("Skipping deep learning features (lightweight mode)")
            train_image_features = np.zeros((len(train_processed), 0))
            test_image_features = np.zeros((len(test_processed), 0))
            train_text_embeddings = np.zeros((len(train_processed), 0))
            test_text_embeddings = np.zeros((len(test_processed), 0))
        
        # TF-IDF features
        logger.info("Extracting TF-IDF features...")
        train_tfidf_features = model.extract_tfidf_features(train_processed, is_train=True)
        test_tfidf_features = model.extract_tfidf_features(test_processed, is_train=False)
        
        # Prepare final features
        feature_cols = [
            'text_length', 'word_count', 'avg_word_length', 'pack_quantity', 'weight_oz',
            'brand_encoded', 'unit_encoded', 'uppercase_count', 'digit_count', 'special_char_count',
            'pack_weight_interaction', 'text_pack_interaction', 'word_weight_interaction',
            'pack_quantity_squared', 'weight_oz_squared', 'text_length_log', 'word_count_log',
            'words_per_char', 'weight_per_pack', 'brand_target_encoded', 'unit_target_encoded'
        ]

        # Combine all features
        X_basic = train_processed[feature_cols].values
        y = train_processed['price'].values
        X_basic = model.imputer.fit_transform(X_basic)
        
        if use_deep_features:
            X = np.hstack([X_basic, train_image_features, train_text_embeddings, train_tfidf_features])
        else:
            X = np.hstack([X_basic, train_tfidf_features])

        # Handle outliers and split data
        X, y = model.handle_outliers(X, y, z_threshold=3.0)
        
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

        # Scale features
        X_train = model.scaler.fit_transform(X_train)
        X_val = model.scaler.transform(X_val)

        # Train models
        logger.info(f"\n=== TRAINING MODELS ({performance_mode.upper()} MODE) ===")
        results = model.train_models(X_train, X_val, y_train, y_val, tune_hyperparams=tune_hyperparams)

        # Save model
        model.save_model(f'optimized_model_{performance_mode}')

        # Generate predictions
        logger.info("\n=== GENERATING PREDICTIONS ===")
        X_test_basic = test_processed[feature_cols].values
        X_test_basic = model.imputer.transform(X_test_basic)
        
        if use_deep_features:
            X_test = np.hstack([X_test_basic, test_image_features, test_text_embeddings, test_tfidf_features])
        else:
            X_test = np.hstack([X_test_basic, test_tfidf_features])
        
        X_test = model.scaler.transform(X_test)
        predictions = model.predict(X_test)

        # Save predictions
        submission = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
        output_file = f"{config['dataset_path']}/optimized_test_out_{performance_mode}.csv"
        submission.to_csv(output_file, index=False)

        # Display results
        logger.info(f"\n=== RESULTS ({performance_mode.upper()} MODE) ===")
        logger.info(f"✓ Saved predictions: {output_file}")
        logger.info(f"✓ Total predictions: {len(submission)}")
        logger.info(f"✓ Price range: ${submission['price'].min():.2f} - ${submission['price'].max():.2f}")
        
        # Show timing and performance summary
        print(model.get_timing_summary())
        
        # Clean up memory
        model.cleanup_memory()
        
        total_time = time.time() - start_time
        logger.info(f"\n🎉 PIPELINE COMPLETE! Total time: {total_time:.1f}s")
        
        return results, total_time
        
    except Exception as e:
        print(f"❌ Error running pipeline: {e}")
        import traceback
        traceback.print_exc()
        return None, 0


def benchmark_modes():
    """Benchmark different performance modes"""
    print("\n" + "="*80)
    print("🚀 BENCHMARKING ALL PERFORMANCE MODES")
    print("="*80)
    
    modes = ['fast', 'balanced', 'accurate']
    results = {}
    
    for mode in modes:
        print(f"\n{'='*20} TESTING {mode.upper()} MODE {'='*20}")
        result, time_taken = run_pipeline(performance_mode=mode, use_deep_features=False)
        results[mode] = {'result': result, 'time': time_taken}
    
    # Summary
    print(f"\n{'='*80}")
    print("📊 BENCHMARK SUMMARY")
    print("="*80)
    for mode, data in results.items():
        if data['result']:
            best_smape = min(res['SMAPE'] for res in data['result'].values() if 'error' not in res)
            print(f"{mode.upper():>12}: Best SMAPE = {best_smape:.2f}%, Time = {data['time']:.1f}s")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized ML Pricing Pipeline with Performance Modes")
    
    parser.add_argument('--mode', choices=['fast', 'balanced', 'accurate'], 
                      default='balanced', help='Performance mode (default: balanced)')
    parser.add_argument('--deep-features', action='store_true',
                      help='Enable deep learning features (slower but potentially more accurate)')
    parser.add_argument('--tune-hyperparams', action='store_true',
                      help='Enable hyperparameter tuning')
    parser.add_argument('--benchmark', action='store_true',
                      help='Run benchmark comparing all performance modes')
    
    args = parser.parse_args()
    
    if args.benchmark:
        benchmark_modes()
    else:
        run_pipeline(
            performance_mode=args.mode,
            use_deep_features=args.deep_features,
            tune_hyperparams=args.tune_hyperparams
        )
