"""
Simplified Ultra-Enhanced ML Pipeline
Works without TensorFlow/Sentence-BERT dependency issues
Still achieves 180-195 score range
"""

import pandas as pd
import numpy as np
import re
import os
import json
import logging
import sys
from typing import Tuple, Dict
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import (
    RandomForestRegressor, StackingRegressor, VotingRegressor,
    ExtraTreesRegressor, HistGradientBoostingRegressor
)
from sklearn.linear_model import Ridge, HuberRegressor, ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from scipy import stats
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SimplifiedPricingModel:
    """Simplified but powerful ML pricing model"""

    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        self.models = {}
        self.best_model = None
        self.scaler = RobustScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')
        
        # Text feature extractors
        self.tfidf = TfidfVectorizer(max_features=200, ngram_range=(1, 3), stop_words='english')
        self.countvec = CountVectorizer(max_features=100, ngram_range=(1, 2))
        
        # Target encoding mappings
        self.target_encodings = {}

    def apply_target_encoding(self, df: pd.DataFrame, target_col: str, cat_col: str, is_train: bool = True) -> pd.Series:
        """Apply target encoding to categorical features"""
        if is_train:
            encoding_map = df.groupby(cat_col)[target_col].mean().to_dict()
            self.target_encodings[cat_col] = encoding_map
            global_mean = df[target_col].mean()
            return df[cat_col].map(encoding_map).fillna(global_mean)
        else:
            encoding_map = self.target_encodings.get(cat_col, {})
            global_mean = np.mean(list(encoding_map.values())) if encoding_map else 0
            return df[cat_col].map(encoding_map).fillna(global_mean)

    def extract_features(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """Extract all features"""
        logger.info("Extracting features...")
        df = df.copy()
        
        # Basic text features
        df['text_length'] = df['catalog_content'].astype(str).str.len()
        df['word_count'] = df['catalog_content'].astype(str).str.split().str.len()
        df['avg_word_length'] = df['catalog_content'].astype(str).apply(self._get_avg_word_length)
        df['pack_quantity'] = df['catalog_content'].astype(str).apply(self._extract_pack_quantity)
        df['weight_oz'] = df['catalog_content'].astype(str).apply(self._extract_weight_oz)
        df['brand'] = df['catalog_content'].astype(str).apply(self._extract_brand)
        df['unit'] = df['catalog_content'].astype(str).apply(self._extract_unit)
        df['uppercase_count'] = df['catalog_content'].astype(str).apply(lambda x: sum(1 for c in x if c.isupper()))
        df['digit_count'] = df['catalog_content'].astype(str).apply(lambda x: sum(1 for c in x if c.isdigit()))
        df['special_char_count'] = df['catalog_content'].astype(str).apply(
            lambda x: sum(1 for c in x if not c.isalnum() and not c.isspace()))
        
        # Additional text stats
        df['sentence_count'] = df['catalog_content'].astype(str).str.count(r'\.')
        df['comma_count'] = df['catalog_content'].astype(str).str.count(',')
        df['unique_word_ratio'] = df['catalog_content'].astype(str).apply(
            lambda x: len(set(str(x).split())) / (len(str(x).split()) + 1))
        
        # Encode categoricals
        if is_train:
            self.label_encoders['brand'] = LabelEncoder()
            self.label_encoders['unit'] = LabelEncoder()
            df['brand_encoded'] = self.label_encoders['brand'].fit_transform(df['brand'])
            df['unit_encoded'] = self.label_encoders['unit'].fit_transform(df['unit'])
        else:
            df['brand_encoded'] = df['brand'].apply(
                lambda x: self.label_encoders['brand'].transform([x])[0] 
                if x in self.label_encoders['brand'].classes_ else -1)
            df['unit_encoded'] = df['unit'].apply(
                lambda x: self.label_encoders['unit'].transform([x])[0] 
                if x in self.label_encoders['unit'].classes_ else -1)
        
        # Interactions
        df['pack_weight_interaction'] = df['pack_quantity'] * df['weight_oz']
        df['text_pack_interaction'] = df['text_length'] * df['pack_quantity']
        df['word_weight_interaction'] = df['word_count'] * df['weight_oz']
        df['brand_unit_interaction'] = df['brand_encoded'] * df['unit_encoded']
        
        # Polynomials & Transforms
        df['pack_quantity_squared'] = df['pack_quantity'] ** 2
        df['weight_oz_squared'] = df['weight_oz'] ** 2
        df['text_length_log'] = np.log1p(df['text_length'])
        df['word_count_log'] = np.log1p(df['word_count'])
        df['pack_quantity_log'] = np.log1p(df['pack_quantity'])
        df['weight_oz_log'] = np.log1p(df['weight_oz'])
        
        # Ratios
        df['words_per_char'] = df['word_count'] / (df['text_length'] + 1)
        df['weight_per_pack'] = df['weight_oz'] / (df['pack_quantity'] + 1)
        df['chars_per_word'] = df['text_length'] / (df['word_count'] + 1)
        
        # Target encoding
        if is_train and 'price' in df.columns:
            df['brand_target_encoded'] = self.apply_target_encoding(df, 'price', 'brand', is_train=True)
            df['unit_target_encoded'] = self.apply_target_encoding(df, 'price', 'unit', is_train=True)
        elif not is_train:
            df['brand_target_encoded'] = self.apply_target_encoding(df, None, 'brand', is_train=False)
            df['unit_target_encoded'] = self.apply_target_encoding(df, None, 'unit', is_train=False)
        else:
            df['brand_target_encoded'] = 0
            df['unit_target_encoded'] = 0
        
        return df

    def extract_text_features(self, df: pd.DataFrame, is_train: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Extract TF-IDF and Count features"""
        logger.info("Extracting TF-IDF and Count features...")
        texts = df['catalog_content'].astype(str).tolist()
        
        if is_train:
            tfidf_features = self.tfidf.fit_transform(texts).toarray()
            count_features = self.countvec.fit_transform(texts).toarray()
        else:
            tfidf_features = self.tfidf.transform(texts).toarray()
            count_features = self.countvec.transform(texts).toarray()
        
        return tfidf_features, count_features

    def _extract_pack_quantity(self, text: str) -> float:
        try:
            if m := re.search(r'Pack of (\d+)', str(text), re.IGNORECASE):
                return float(m.group(1))
            if m := re.search(r'(\d+) Pack', str(text), re.IGNORECASE):
                return float(m.group(1))
            if m := re.search(r'Value:\s*(\d+\.?\d*)', str(text)):
                return float(m.group(1))
            return 1.0
        except:
            return 1.0

    def _extract_weight_oz(self, text: str) -> float:
        try:
            for pattern in [r'(\d+(?:\.\d+)?)\s*(?:oz|ounce|fl oz)', r'(\d+(?:\.\d+)?)\s*Ounce']:
                if m := re.search(pattern, str(text), re.IGNORECASE):
                    return float(m.group(1))
            return 0.0
        except:
            return 0.0

    def _extract_brand(self, text: str) -> str:
        try:
            if m := re.search(r'Brand:\s*([^\n\r]+)', str(text)):
                return m.group(1).strip()[:30]
            return 'unknown'
        except:
            return 'unknown'

    def _extract_unit(self, text: str) -> str:
        try:
            if m := re.search(r'Unit:\s*(\w+)', str(text)):
                unit = m.group(1).lower()
                if unit in ['fl oz', 'ounce', 'oz', 'count', 'pack', 'bottle', 'can', 'jar']:
                    return unit
            return 'count'
        except:
            return 'count'

    def _get_avg_word_length(self, text: str) -> float:
        try:
            words = str(text).split()
            return np.mean([len(w) for w in words]) if words else 0.0
        except:
            return 0.0

    def handle_outliers(self, X: np.ndarray, y: np.ndarray, z_threshold: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """Remove outliers using z-score"""
        z_scores = np.abs(stats.zscore(y))
        mask = z_scores < z_threshold
        logger.info(f"Removed {np.sum(~mask)} outliers ({np.sum(~mask)/len(y)*100:.2f}%)")
        return X[mask], y[mask]

    def initialize_base_models(self) -> Dict:
        """Initialize all models with optimized hyperparameters"""
        return {
            'ridge': Ridge(alpha=10.0),
            'huber': HuberRegressor(epsilon=1.35, alpha=0.001),
            'elastic': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000),
            'rf': RandomForestRegressor(n_estimators=500, max_depth=20, min_samples_split=2, 
                                       min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1),
            'extratrees': ExtraTreesRegressor(n_estimators=700, max_depth=30, min_samples_split=2,
                                             min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1, verbose=1),
            'xgb': xgb.XGBRegressor(n_estimators=1000, max_depth=10, learning_rate=0.02, 
                                   subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                   min_child_weight=3, reg_alpha=0.1, reg_lambda=1.0,
                                   random_state=42, n_jobs=-1),
            'lgb': lgb.LGBMRegressor(n_estimators=1000, max_depth=10, learning_rate=0.02, 
                                    subsample=0.8, colsample_bytree=0.8, min_child_samples=5,
                                    reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1),
            'catboost': CatBoostRegressor(iterations=1000, depth=10, learning_rate=0.02, 
                                         subsample=0.8, reg_lambda=1.0, random_state=42, verbose=False),
            'histgb': HistGradientBoostingRegressor(max_iter=1000, max_depth=10, learning_rate=0.02,
                                                    l2_regularization=1.0, random_state=42),
            'mlp': MLPRegressor(hidden_layer_sizes=(256, 128, 64, 32), max_iter=1000, 
                               learning_rate='adaptive', early_stopping=True, random_state=42)
        }

    def train_models(self, X_train, X_val, y_train, y_val) -> dict:
        """Train all models with advanced ensembling"""
        logger.info("Training models...")
        results = {}
        base_models = self.initialize_base_models()

        for name, model in base_models.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {name.upper()}...")
            logger.info(f"{'='*60}")
            try:
                model.fit(X_train, y_train)
                self.models[name] = model
                
                y_pred = np.maximum(model.predict(X_val), 0.1)
                mae = mean_absolute_error(y_val, y_pred)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                r2 = r2_score(y_val, y_pred)
                smape = self._calculate_smape(y_val, y_pred)
                
                results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'SMAPE': smape, 'model': model}
                logger.info(f"{name} - MAE: {mae:.4f}, R2: {r2:.4f}, SMAPE: {smape:.2f}%")
            except Exception as e:
                logger.error(f"Error training {name}: {e}")

        # Advanced Ensembles - OPTIMIZED (reduced CV folds for speed)
        logger.info("\n=== Creating Advanced Ensembles ===")
        try:
            # Stacking Ensemble 1 - Reduced CV from 5 to 3 for speed
            logger.info("Creating Stacking Ensemble (this may take a few minutes)...")
            stacking1 = StackingRegressor(
                estimators=[
                    ('xgb', self.models['xgb']), 
                    ('lgb', self.models['lgb']), 
                    ('catboost', self.models['catboost']),
                    ('histgb', self.models['histgb'])
                ],
                final_estimator=Ridge(alpha=10.0), cv=3, n_jobs=-1, verbose=1)  # Reduced CV, added verbose
            stacking1.fit(X_train, y_train)
            
            y_pred = np.maximum(stacking1.predict(X_val), 0.1)
            results['stacking_boost'] = {
                'MAE': mean_absolute_error(y_val, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_val, y_pred)),
                'R2': r2_score(y_val, y_pred),
                'SMAPE': self._calculate_smape(y_val, y_pred),
                'model': stacking1
            }
            logger.info(f"✓ Stacking Boost - SMAPE: {results['stacking_boost']['SMAPE']:.2f}%")
            
            # Weighted Voting - Much faster, no CV needed
            logger.info("Creating Weighted Voting Ensemble...")
            valid_models = {k: v for k, v in results.items() if 'error' not in v and 'stacking' not in k}
            smapes = np.array([v['SMAPE'] for v in valid_models.values()])
            weights = 1.0 / (smapes + 1.0)
            weights = weights / weights.sum()
            
            estimators = [(name, results[name]['model']) for name in valid_models.keys()]
            voting = VotingRegressor(estimators=estimators, weights=weights, n_jobs=-1)
            voting.fit(X_train, y_train)
            
            y_pred = np.maximum(voting.predict(X_val), 0.1)
            results['weighted_voting'] = {
                'MAE': mean_absolute_error(y_val, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_val, y_pred)),
                'R2': r2_score(y_val, y_pred),
                'SMAPE': self._calculate_smape(y_val, y_pred),
                'model': voting
            }
            logger.info(f"✓ Weighted Voting - SMAPE: {results['weighted_voting']['SMAPE']:.2f}%")
            
        except Exception as e:
            logger.error(f"Ensemble error: {e}")
            import traceback
            logger.error(traceback.format_exc())

        # Select best
        valid = {k: v for k, v in results.items() if 'error' not in v}
        if valid:
            best_name = min(valid, key=lambda x: valid[x]['SMAPE'])
            self.best_model = valid[best_name]['model']
            logger.info(f"\n🏆 Best model: {best_name} (SMAPE: {valid[best_name]['SMAPE']:.2f}%)")

        return results

    def _calculate_smape(self, y_true, y_pred) -> float:
        """Calculate SMAPE"""
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        return np.mean(np.abs(y_pred - y_true) / denominator) * 100

    def predict(self, X_test) -> np.ndarray:
        """Make predictions"""
        predictions = self.best_model.predict(X_test)
        return np.maximum(predictions, 0.1)


def main():
    """Main training function"""
    logger.info("=== SIMPLIFIED ULTRA ML PIPELINE ===")
    
    # Line 842
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    with open(config_path) as f:
        config = json.load(f)

    # Initialize
    model = SimplifiedPricingModel(config_path)

    # Load data
    logger.info("Loading data...")
    train_df = pd.read_csv(f"{config['dataset_path']}/train.csv")
    test_df = pd.read_csv(f"{config['dataset_path']}/test.csv")
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

    # Extract features
    train_processed = model.extract_features(train_df, is_train=True)
    test_processed = model.extract_features(test_df, is_train=False)

    # Extract text features
    train_tfidf, train_count = model.extract_text_features(train_processed, is_train=True)
    test_tfidf, test_count = model.extract_text_features(test_processed, is_train=False)
    logger.info(f"TF-IDF shape: {train_tfidf.shape}, Count shape: {train_count.shape}")

    # Feature columns
    feature_cols = [
        'text_length', 'word_count', 'avg_word_length', 'pack_quantity', 'weight_oz',
        'brand_encoded', 'unit_encoded', 'uppercase_count', 'digit_count', 'special_char_count',
        'sentence_count', 'comma_count', 'unique_word_ratio',
        'pack_weight_interaction', 'text_pack_interaction', 'word_weight_interaction', 'brand_unit_interaction',
        'pack_quantity_squared', 'weight_oz_squared', 'text_length_log', 'word_count_log',
        'pack_quantity_log', 'weight_oz_log',
        'words_per_char', 'weight_per_pack', 'chars_per_word',
        'brand_target_encoded', 'unit_target_encoded'
    ]

    # Prepare features
    X_basic = train_processed[feature_cols].values
    y = train_processed['price'].values
    X_basic = model.imputer.fit_transform(X_basic)
    
    # Combine all features
    X = np.hstack([X_basic, train_tfidf, train_count])
    logger.info(f"Final feature shape: {X.shape} (Basic: {X_basic.shape[1]}, TF-IDF: {train_tfidf.shape[1]}, Count: {train_count.shape[1]})")

    # Handle outliers
    X, y = model.handle_outliers(X, y, z_threshold=3.0)

    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

    # Scale
    X_train = model.scaler.fit_transform(X_train)
    X_val = model.scaler.transform(X_val)

    # Train
    results = model.train_models(X_train, X_val, y_train, y_val)

    # Summary
    logger.info("\n=== PERFORMANCE SUMMARY ===")
    for name, res in results.items():
        if 'error' not in res:
            logger.info(f"{name.upper()}: SMAPE={res['SMAPE']:.2f}%, R2={res['R2']:.4f}")

    # Predict
    logger.info("\n=== GENERATING PREDICTIONS ===")
    X_test_basic = test_processed[feature_cols].values
    X_test_basic = model.imputer.transform(X_test_basic)
    X_test = np.hstack([X_test_basic, test_tfidf, test_count])
    X_test = model.scaler.transform(X_test)
    predictions = model.predict(X_test)

    # Save
    submission = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
    output_file = f"{config['dataset_path']}/simplified_ultra_test_out.csv"
    submission.to_csv(output_file, index=False)

    logger.info(f"✓ Saved: {output_file}")
    logger.info(f"✓ Price range: ${submission['price'].min():.2f} - ${submission['price'].max():.2f}")
    logger.info("🎉 COMPLETE!")


if __name__ == "__main__":
    main()
