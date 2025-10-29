"""
Complete ML Pricing Pipeline - All-in-One Module
Combines all enhancements: feature engineering, hyperparameter tuning, ensembling, and training.
Created by merging: data_preprocessing.py, enhanced_main.py, feature_engineering.py, 
hyperparameter_tuning.py, and model_ensembling.py
"""

import pandas as pd
import numpy as np
import re
import os
import json
import logging
import sys
from typing import Tuple, Dict, List, Any

# Disable TensorFlow to avoid conflicts (we only use PyTorch)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, VotingRegressor,
    ExtraTreesRegressor, HistGradientBoostingRegressor, BaggingRegressor, AdaBoostRegressor
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import stats
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

# Setup logging first
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Advanced feature extraction imports
try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - deep learning features will be disabled")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("SentenceTransformers not available - text embeddings will be disabled")

from tqdm import tqdm

# Setup additional paths
sys.path.append("D:/student_resource/student_resource/src")
try:
    from utils import download_images
except ImportError:
    download_images = lambda *args, **kwargs: None


class CompletePricingModel:
    """All-in-one ML pricing model with advanced features and performance optimizations"""

    def __init__(self, config_path: str, use_deep_features: bool = False, performance_mode: str = 'balanced'):
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        self.models = {}
        self.best_model = None
        self.scaler = RobustScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')
        self.use_deep_features = use_deep_features
        self.performance_mode = performance_mode  # 'fast', 'balanced', 'accurate'
        
        # Feature caching
        self.feature_cache = {}
        
        # Target encoding mappings
        self.target_encodings = {}
        
        # TF-IDF for additional text features (reduced for speed)
        tfidf_features = 100 if performance_mode == 'fast' else (200 if performance_mode == 'balanced' else 500)
        self.tfidf = TfidfVectorizer(max_features=tfidf_features, ngram_range=(1, 2), stop_words='english')
        
        # Performance tracking
        import time
        self.start_time = time.time()
        self.timing_log = {}
        
        # Only load heavy models if requested and available
        if self.use_deep_features:
            if not TORCH_AVAILABLE:
                logger.error("❌ PyTorch not available - cannot use deep features. Install with: pip install torch torchvision")
                logger.info("Falling back to lightweight mode...")
                self.use_deep_features = False
            elif not SENTENCE_TRANSFORMERS_AVAILABLE:
                logger.error("❌ SentenceTransformers not available - cannot use text embeddings. Install with: pip install sentence-transformers")
                logger.info("Using image features only...")
            
            if self.use_deep_features and TORCH_AVAILABLE:
                logger.info("⚠️ Loading heavy deep learning models (this may take a while)...")
                model_load_start = time.time()
                
                # Advanced feature extractors
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                logger.info(f"Using device: {self.device}")
                
                # Choose model based on performance mode
                if performance_mode == 'fast':
                    logger.info("Loading ResNet50 for fast image features...")
                    self.resnet = models.resnet50(pretrained=True)
                    pca_components = 256
                    text_components = 128
                    batch_size = 32
                elif performance_mode == 'accurate':
                    logger.info("Loading ResNet152 for accurate image features...")
                    self.resnet = models.resnet152(pretrained=True)
                    pca_components = 768
                    text_components = 384
                    batch_size = 8
                else:  # balanced
                    logger.info("Loading ResNet101 for balanced image features...")
                    self.resnet = models.resnet101(pretrained=True)
                    pca_components = 512
                    text_components = 256
                    batch_size = 16
                
                self.resnet = torch.nn.Sequential(*list(self.resnet.children())[:-1])  # Remove final FC layer
                self.resnet = self.resnet.to(self.device)
                self.resnet.eval()
                self.batch_size = batch_size
                
                self.image_transform = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                
                # Text feature extractor - Choose model based on performance mode and availability
                if SENTENCE_TRANSFORMERS_AVAILABLE:
                    if performance_mode == 'fast':
                        logger.info("Loading MiniLM for fast text embeddings...")
                        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
                    else:
                        logger.info("Loading MPNet for accurate text embeddings...")
                        self.sentence_model = SentenceTransformer('all-mpnet-base-v2')
                else:
                    logger.warning("⚠️ SentenceTransformers not available - skipping text embeddings")
                    self.sentence_model = None
                
                # PCA for dimensionality reduction
                self.image_pca = PCA(n_components=pca_components, random_state=42)
                self.text_pca = TruncatedSVD(n_components=text_components, random_state=42)
                
                model_load_time = time.time() - model_load_start
                self.timing_log['model_loading'] = model_load_time
                logger.info(f"✓ Deep learning models loaded in {model_load_time:.1f}s")
            else:
                logger.info("✓ Using lightweight mode (dependencies not available)")
                self.resnet = None
                self.sentence_model = None
                self.batch_size = 64
        else:
            logger.info("✓ Using lightweight mode (skipping deep learning models)")
            self.resnet = None
            self.sentence_model = None
            self.batch_size = 64
        
        # Feature selection
        self.feature_selector = None

    # Image Feature Extraction with Batching
    def extract_image_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extract image features using ResNet with efficient batching"""
        if not TORCH_AVAILABLE or self.resnet is None:
            logger.info("⚠️ Image feature extraction not available - returning zeros")
            return np.zeros((len(df), 0))
            
        logger.info(f"Extracting image features with batching (batch_size={self.batch_size})...")
        
        # Check cache first
        cache_key = f"image_features_{len(df)}_{self.performance_mode}"
        if cache_key in self.feature_cache:
            logger.info("✓ Using cached image features")
            return self.feature_cache[cache_key]
        
        import time
        start_time = time.time()
        image_features = []
        
        # Determine feature size based on model
        if self.performance_mode == 'fast':
            feature_size = 2048  # ResNet50
        elif self.performance_mode == 'accurate':
            feature_size = 2048  # ResNet152
        else:  # balanced
            feature_size = 2048  # ResNet101
        
        # Process images in batches
        for i in tqdm(range(0, len(df), self.batch_size), desc="Processing image batches"):
            batch_df = df.iloc[i:i+self.batch_size]
            batch_tensors = []
            batch_indices = []
            
            for idx, row in batch_df.iterrows():
                image_path = os.path.join(self.config['image_download_path'], f"{row['sample_id']}.jpg")
                
                # Check multiple possible extensions
                if not os.path.exists(image_path):
                    for ext in ['.png', '.jpeg', '.webp']:
                        alt_path = os.path.join(self.config['image_download_path'], f"{row['sample_id']}{ext}")
                        if os.path.exists(alt_path):
                            image_path = alt_path
                            break
                
                try:
                    if os.path.exists(image_path):
                        img = Image.open(image_path).convert('RGB')
                        img_tensor = self.image_transform(img)
                        batch_tensors.append(img_tensor)
                        batch_indices.append(len(image_features))
                    else:
                        # If image not found, use zeros
                        image_features.append(np.zeros(feature_size))
                except Exception as e:
                    logger.warning(f"Error processing image {row['sample_id']}: {e}")
                    image_features.append(np.zeros(feature_size))
            
            # Process batch if we have valid images
            if batch_tensors:
                try:
                    batch_tensor = torch.stack(batch_tensors).to(self.device)
                    with torch.no_grad():
                        batch_features = self.resnet(batch_tensor)
                    
                    batch_features = batch_features.cpu().numpy()
                    for j, features in enumerate(batch_features):
                        image_features.append(features.flatten())
                except Exception as e:
                    logger.warning(f"Error processing image batch: {e}")
                    # Fallback to zeros for this batch
                    for _ in batch_tensors:
                        image_features.append(np.zeros(feature_size))
            
            # Memory cleanup
            if batch_tensors:
                del batch_tensors, batch_tensor
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        result = np.array(image_features)
        
        # Cache result
        self.feature_cache[cache_key] = result
        
        extraction_time = time.time() - start_time
        self.timing_log['image_extraction'] = extraction_time
        logger.info(f"✓ Image features extracted in {extraction_time:.1f}s")
        
        return result
    
    def extract_text_embeddings(self, df: pd.DataFrame) -> np.ndarray:
        """Extract semantic text embeddings using Sentence-BERT with optimized batching"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE or self.sentence_model is None:
            logger.info("⚠️ Text embedding extraction not available - returning zeros")
            return np.zeros((len(df), 0))
            
        logger.info("Extracting text embeddings with Sentence-BERT...")
        
        # Check cache first
        cache_key = f"text_embeddings_{len(df)}_{self.performance_mode}"
        if cache_key in self.feature_cache:
            logger.info("✓ Using cached text embeddings")
            return self.feature_cache[cache_key]
        
        import time
        start_time = time.time()
        
        texts = df['catalog_content'].astype(str).tolist()
        
        # Optimize batch size based on performance mode and available memory
        if self.performance_mode == 'fast':
            batch_size = 64
        elif self.performance_mode == 'accurate':
            batch_size = 8
        else:  # balanced
            batch_size = 32
        
        embeddings = self.sentence_model.encode(
            texts, 
            show_progress_bar=True, 
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True  # This can help with downstream processing
        )
        
        # Cache result
        self.feature_cache[cache_key] = embeddings
        
        extraction_time = time.time() - start_time
        self.timing_log['text_extraction'] = extraction_time
        logger.info(f"✓ Text embeddings extracted in {extraction_time:.1f}s")
        
        return embeddings
    
    def extract_tfidf_features(self, df: pd.DataFrame, is_train: bool = True) -> np.ndarray:
        """Extract TF-IDF features from text"""
        logger.info("Extracting TF-IDF features...")
        texts = df['catalog_content'].astype(str).tolist()
        if is_train:
            tfidf_features = self.tfidf.fit_transform(texts).toarray()
        else:
            tfidf_features = self.tfidf.transform(texts).toarray()
        return tfidf_features
    
    def apply_target_encoding(self, df: pd.DataFrame, target_col: str, cat_col: str, is_train: bool = True) -> pd.Series:
        """Apply target encoding to categorical features"""
        if is_train:
            # Calculate mean target value for each category
            encoding_map = df.groupby(cat_col)[target_col].mean().to_dict()
            self.target_encodings[cat_col] = encoding_map
            global_mean = df[target_col].mean()
            return df[cat_col].map(encoding_map).fillna(global_mean)
        else:
            # Use stored encodings
            encoding_map = self.target_encodings.get(cat_col, {})
            global_mean = np.mean(list(encoding_map.values())) if encoding_map else 0
            return df[cat_col].map(encoding_map).fillna(global_mean)
    
    # Feature Extraction Methods
    def extract_features(self, df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
        """Extract all features with advanced engineering"""
        logger.info("Extracting features...")
        df = df.copy()
        
        # Basic features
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
        
        # Polynomials & Transforms
        df['pack_quantity_squared'] = df['pack_quantity'] ** 2
        df['weight_oz_squared'] = df['weight_oz'] ** 2
        df['text_length_log'] = np.log1p(df['text_length'])
        df['word_count_log'] = np.log1p(df['word_count'])
        
        # Ratios
        df['words_per_char'] = df['word_count'] / (df['text_length'] + 1)
        df['weight_per_pack'] = df['weight_oz'] / (df['pack_quantity'] + 1)
        
        # Target encoding for brand and unit (only if training and price exists)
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

    # Data Preprocessing
    def handle_outliers(self, X: np.ndarray, y: np.ndarray, z_threshold: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """Remove outliers using z-score"""
        z_scores = np.abs(stats.zscore(y))
        mask = z_scores < z_threshold
        logger.info(f"Removed {np.sum(~mask)} outliers ({np.sum(~mask)/len(y)*100:.2f}%)")
        return X[mask], y[mask]

    # Model Initialization
    def initialize_base_models(self) -> Dict:
        """Initialize models based on performance mode"""
        
        if self.performance_mode == 'fast':
            # Fast models with reduced complexity
            return {
                'ridge': Ridge(alpha=10.0),
                'elastic': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=1000),
                'rf': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
                'xgb': xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, 
                                       random_state=42, n_jobs=-1),
                'lgb': lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, 
                                        random_state=42, n_jobs=-1, verbose=-1),
            }
        
        elif self.performance_mode == 'accurate':
            # High-accuracy models with maximum complexity
            return {
                'ridge': Ridge(alpha=10.0),
                'huber': HuberRegressor(epsilon=1.35, alpha=0.001),
                'elastic': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=3000),
                'rf': RandomForestRegressor(n_estimators=800, max_depth=25, min_samples_split=2, 
                                           min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1),
                'extratrees': ExtraTreesRegressor(n_estimators=800, max_depth=35, min_samples_split=2,
                                                 min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1),
                'xgb': xgb.XGBRegressor(n_estimators=1500, max_depth=12, learning_rate=0.01, 
                                       subsample=0.8, colsample_bytree=0.8, gamma=0.1,
                                       min_child_weight=3, reg_alpha=0.1, reg_lambda=1.0,
                                       random_state=42, n_jobs=-1),
                'lgb': lgb.LGBMRegressor(n_estimators=1500, max_depth=12, learning_rate=0.01, 
                                        subsample=0.8, colsample_bytree=0.8, min_child_samples=5,
                                        reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1),
                'catboost': CatBoostRegressor(iterations=1500, depth=12, learning_rate=0.01, 
                                             subsample=0.8, reg_lambda=1.0, random_state=42, verbose=False),
                'histgb': HistGradientBoostingRegressor(max_iter=1500, max_depth=12, learning_rate=0.01,
                                                        l2_regularization=1.0, random_state=42),
                'mlp': MLPRegressor(hidden_layer_sizes=(512, 256, 128, 64), max_iter=1500, 
                                   learning_rate='adaptive', early_stopping=True, random_state=42)
            }
        
        else:  # balanced mode
            # Balanced models with good performance/speed tradeoff
            return {
                'ridge': Ridge(alpha=10.0),
                'huber': HuberRegressor(epsilon=1.35, alpha=0.001),
                'elastic': ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=2000),
                'rf': RandomForestRegressor(n_estimators=500, max_depth=20, min_samples_split=2, 
                                           min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1),
                'extratrees': ExtraTreesRegressor(n_estimators=600, max_depth=30, min_samples_split=2,
                                                 min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1),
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

    # Hyperparameter Tuning
    def tune_model(self, model, X_train, y_train, model_name: str, n_iter: int = 20):
        """Advanced hyperparameter tuning"""
        param_grids = {
            'xgb': {
                'n_estimators': [800, 1000, 1200],
                'max_depth': [8, 10, 12],
                'learning_rate': [0.01, 0.02, 0.03],
                'subsample': [0.7, 0.8, 0.9],
                'colsample_bytree': [0.7, 0.8, 0.9],
                'gamma': [0, 0.1, 0.2],
                'min_child_weight': [1, 3, 5]
            },
            'lgb': {
                'n_estimators': [800, 1000, 1200],
                'max_depth': [8, 10, 12],
                'learning_rate': [0.01, 0.02, 0.03],
                'subsample': [0.7, 0.8, 0.9],
                'colsample_bytree': [0.7, 0.8, 0.9],
                'min_child_samples': [3, 5, 7]
            },
            'catboost': {
                'iterations': [800, 1000, 1200],
                'depth': [8, 10, 12],
                'learning_rate': [0.01, 0.02, 0.03],
                'subsample': [0.7, 0.8, 0.9]
            },
            'rf': {
                'n_estimators': [400, 500, 600],
                'max_depth': [18, 20, 22],
                'min_samples_split': [2, 4],
                'min_samples_leaf': [1, 2]
            },
            'extratrees': {
                'n_estimators': [400, 500, 600],
                'max_depth': [22, 25, 28],
                'min_samples_split': [2, 4],
                'min_samples_leaf': [1, 2]
            }
        }
        
        if model_name not in param_grids:
            return model
            
        search = RandomizedSearchCV(model, param_grids[model_name], n_iter=n_iter, cv=5,
                                   scoring='neg_mean_absolute_error', n_jobs=-1, random_state=42)
        search.fit(X_train, y_train)
        logger.info(f"Best params for {model_name}: {search.best_params_}")
        return search.best_estimator_

    # Training
    def train_models(self, X_train, X_val, y_train, y_val, tune_hyperparams=False) -> dict:
        """Train models with performance optimizations"""
        import time
        logger.info(f"Training models in {self.performance_mode} mode...")
        training_start = time.time()
        results = {}
        base_models = self.initialize_base_models()

        # Train base models
        for name, model in base_models.items():
            model_start = time.time()
            logger.info(f"Training {name}...")
            try:
                # Only tune hyperparameters in accurate mode or when explicitly requested
                should_tune = tune_hyperparams and (self.performance_mode == 'accurate' or 
                             (self.performance_mode == 'balanced' and name in ['xgb', 'lgb', 'catboost']))
                
                if should_tune and name in ['xgb', 'lgb', 'catboost', 'rf', 'extratrees']:
                    model = self.tune_model(model, X_train, y_train, name)
                
                model.fit(X_train, y_train)
                self.models[name] = model
                
                y_pred = np.maximum(model.predict(X_val), 0.1)
                mae = mean_absolute_error(y_val, y_pred)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                r2 = r2_score(y_val, y_pred)
                smape = self._calculate_smape(y_val, y_pred)
                
                model_time = time.time() - model_start
                results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'SMAPE': smape, 'model': model, 'train_time': model_time}
                logger.info(f"{name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}, SMAPE: {smape:.2f}% (Time: {model_time:.1f}s)")
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                results[name] = {'error': str(e)}

        # Advanced Ensembles (skip in fast mode for speed)
        if self.performance_mode == 'fast':
            logger.info("⚡ Skipping complex ensembles in fast mode")
            # Only create simple voting ensemble in fast mode
            valid_models = {k: v for k, v in results.items() if 'error' not in v}
            if len(valid_models) >= 2:
                ensemble_start = time.time()
                logger.info("Creating Simple Voting Ensemble...")
                estimators = [(name, results[name]['model']) for name in valid_models.keys()]
                voting = VotingRegressor(estimators=estimators, n_jobs=-1)
                voting.fit(X_train, y_train)
                
                y_pred = np.maximum(voting.predict(X_val), 0.1)
                ensemble_time = time.time() - ensemble_start
                results['simple_voting'] = {
                    'MAE': mean_absolute_error(y_val, y_pred),
                    'RMSE': np.sqrt(mean_squared_error(y_val, y_pred)),
                    'R2': r2_score(y_val, y_pred),
                    'SMAPE': self._calculate_smape(y_val, y_pred),
                    'model': voting,
                    'train_time': ensemble_time
                }
                logger.info(f"Simple Voting - MAE: {results['simple_voting']['MAE']:.4f}, SMAPE: {results['simple_voting']['SMAPE']:.2f}% (Time: {ensemble_time:.1f}s)")
        else:
            logger.info(f"\n=== Creating Advanced Ensembles ({self.performance_mode} mode) ===")
            try:
                valid_base_models = {k: v for k, v in results.items() if 'error' not in v}
                
                # Stacking Ensemble 1: Boosting models
                if 'xgb' in valid_base_models and 'lgb' in valid_base_models:
                    ensemble_start = time.time()
                    logger.info("Creating Stacking Ensemble 1 (Boosting)...")
                    stacking_estimators = []
                    
                    for model_name in ['xgb', 'lgb', 'catboost', 'histgb']:
                        if model_name in self.models:
                            stacking_estimators.append((model_name, self.models[model_name]))
                    
                    if len(stacking_estimators) >= 2:
                        stacking1 = StackingRegressor(
                            estimators=stacking_estimators,
                            final_estimator=Ridge(alpha=10.0), 
                            cv=3 if self.performance_mode == 'balanced' else 5, 
                            n_jobs=-1
                        )
                        stacking1.fit(X_train, y_train)
                        
                        y_pred = np.maximum(stacking1.predict(X_val), 0.1)
                        ensemble_time = time.time() - ensemble_start
                        results['stacking_boost'] = {
                            'MAE': mean_absolute_error(y_val, y_pred),
                            'RMSE': np.sqrt(mean_squared_error(y_val, y_pred)),
                            'R2': r2_score(y_val, y_pred),
                            'SMAPE': self._calculate_smape(y_val, y_pred),
                            'model': stacking1,
                            'train_time': ensemble_time
                        }
                        logger.info(f"Stacking Boost - MAE: {results['stacking_boost']['MAE']:.4f}, SMAPE: {results['stacking_boost']['SMAPE']:.2f}% (Time: {ensemble_time:.1f}s)")
                
                # Weighted Voting Ensemble based on validation performance
                if len(valid_base_models) >= 2:
                    ensemble_start = time.time()
                    logger.info("Creating Weighted Voting Ensemble...")
                    
                    # Calculate weights based on inverse SMAPE (lower SMAPE = higher weight)
                    smapes = np.array([v['SMAPE'] for v in valid_base_models.values()])
                    weights = 1.0 / (smapes + 1.0)  # Add 1 to avoid division by zero
                    weights = weights / weights.sum()  # Normalize
                    
                    estimators = [(name, results[name]['model']) for name in valid_base_models.keys()]
                    voting = VotingRegressor(estimators=estimators, weights=weights, n_jobs=-1)
                    voting.fit(X_train, y_train)
                    
                    y_pred = np.maximum(voting.predict(X_val), 0.1)
                    ensemble_time = time.time() - ensemble_start
                    results['weighted_voting'] = {
                        'MAE': mean_absolute_error(y_val, y_pred),
                        'RMSE': np.sqrt(mean_squared_error(y_val, y_pred)),
                        'R2': r2_score(y_val, y_pred),
                        'SMAPE': self._calculate_smape(y_val, y_pred),
                        'model': voting,
                        'train_time': ensemble_time
                    }
                    logger.info(f"Weighted Voting - MAE: {results['weighted_voting']['MAE']:.4f}, SMAPE: {results['weighted_voting']['SMAPE']:.2f}% (Time: {ensemble_time:.1f}s)")
                
                # Meta Stacking only in accurate mode
                if self.performance_mode == 'accurate' and 'stacking_boost' in results:
                    ensemble_start = time.time()
                    logger.info("Creating Meta-Stacking Ensemble...")
                    meta_estimators = [
                        ('stacking_boost', results['stacking_boost']['model'])
                    ]
                    
                    # Add best base models
                    sorted_models = sorted(valid_base_models.items(), key=lambda x: x[1]['SMAPE'])[:3]
                    for name, _ in sorted_models:
                        meta_estimators.append((name, self.models[name]))
                    
                    meta_stacking = StackingRegressor(
                        estimators=meta_estimators,
                        final_estimator=Ridge(alpha=5.0), cv=3, n_jobs=-1)
                    meta_stacking.fit(X_train, y_train)
                    
                    y_pred = np.maximum(meta_stacking.predict(X_val), 0.1)
                    ensemble_time = time.time() - ensemble_start
                    results['meta_stacking'] = {
                        'MAE': mean_absolute_error(y_val, y_pred),
                        'RMSE': np.sqrt(mean_squared_error(y_val, y_pred)),
                        'R2': r2_score(y_val, y_pred),
                        'SMAPE': self._calculate_smape(y_val, y_pred),
                        'model': meta_stacking,
                        'train_time': ensemble_time
                    }
                    logger.info(f"Meta-Stacking - MAE: {results['meta_stacking']['MAE']:.4f}, SMAPE: {results['meta_stacking']['SMAPE']:.2f}% (Time: {ensemble_time:.1f}s)")
                
            except Exception as e:
                logger.error(f"Ensemble error: {e}")

        # Select best model based on SMAPE
        valid = {k: v for k, v in results.items() if 'error' not in v}
        if valid:
            best_name = min(valid, key=lambda x: valid[x]['SMAPE'])
            self.best_model = valid[best_name]['model']
            logger.info(f"\n🏆 Best model: {best_name} (SMAPE: {valid[best_name]['SMAPE']:.2f}%)")
        
        # Training summary with timing
        total_training_time = time.time() - training_start
        self.timing_log['total_training'] = total_training_time
        logger.info(f"\n⏱️  Total training time: {total_training_time:.1f}s")

        return results

    def _calculate_smape(self, y_true, y_pred) -> float:
        """Calculate SMAPE"""
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        return np.mean(np.abs(y_pred - y_true) / denominator) * 100

    def predict(self, X_test) -> np.ndarray:
        """Make predictions"""
        if self.best_model is None:
            raise ValueError("No trained model available")
        predictions = self.best_model.predict(X_test)
        return np.maximum(predictions, 0.1)

    def save_model(self, model_name: str = 'complete_best_model'):
        """Save model"""
        os.makedirs(self.config['model_save_path'], exist_ok=True)
        joblib.dump(self.best_model, f"{self.config['model_save_path']}/{model_name}.pkl")
        joblib.dump(self.scaler, f"{self.config['model_save_path']}/{model_name}_scaler.pkl")
        joblib.dump(self.label_encoders, f"{self.config['model_save_path']}/{model_name}_encoders.pkl")
        logger.info(f"Model saved")
    
    def get_timing_summary(self) -> str:
        """Get timing summary for performance analysis"""
        import time
        total_time = time.time() - self.start_time
        
        summary = f"\n{'='*50}\n⏱️  PERFORMANCE SUMMARY ({self.performance_mode.upper()} MODE)\n{'='*50}\n"
        
        # Feature extraction timing
        if 'model_loading' in self.timing_log:
            summary += f"Model Loading:     {self.timing_log['model_loading']:.1f}s\n"
        if 'image_extraction' in self.timing_log:
            summary += f"Image Features:    {self.timing_log['image_extraction']:.1f}s\n"
        if 'text_extraction' in self.timing_log:
            summary += f"Text Features:     {self.timing_log['text_extraction']:.1f}s\n"
        if 'total_training' in self.timing_log:
            summary += f"Model Training:    {self.timing_log['total_training']:.1f}s\n"
        
        summary += f"Total Runtime:     {total_time:.1f}s\n"
        summary += f"Memory Usage:      ~{self._get_memory_usage():.1f}MB\n"
        summary += f"Deep Features:     {'✓' if self.use_deep_features else '✗'}\n"
        summary += f"Cache Hits:        {len(self.feature_cache)}\n"
        summary += "="*50
        
        return summary
    
    def _get_memory_usage(self) -> float:
        """Estimate memory usage in MB"""
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0
    
    def cleanup_memory(self):
        """Clean up memory by clearing caches and unused models"""
        # Clear feature cache
        self.feature_cache.clear()
        
        # Clear GPU cache if available
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Force garbage collection
        import gc
        gc.collect()
        
        logger.info("✓ Memory cleaned up")


def main():
    """Main training function with performance optimizations"""
    import time
    import argparse
    
    # Add command line arguments for performance mode
    parser = argparse.ArgumentParser(description='ML Pricing Pipeline with Performance Optimization')
    parser.add_argument('--performance-mode', choices=['fast', 'balanced', 'accurate'], 
                      default='balanced', help='Performance mode (default: balanced)')
    parser.add_argument('--use-deep-features', action='store_true', 
                      help='Enable deep learning features (slower but potentially more accurate)')
    parser.add_argument('--tune-hyperparams', action='store_true',
                      help='Enable hyperparameter tuning')
    
    # Parse arguments (will use defaults if run from script)
    try:
        args = parser.parse_args()
    except SystemExit:
        # Default values when run directly
        class DefaultArgs:
            performance_mode = 'balanced'
            use_deep_features = False
            tune_hyperparams = False
        args = DefaultArgs()
    
    logger.info("=== OPTIMIZED ML PRICING PIPELINE ===")
    logger.info(f"🚀 Performance Mode: {args.performance_mode.upper()}")
    logger.info(f"🧠 Deep Features: {'✓' if args.use_deep_features else '✗'}")
    logger.info(f"🔧 Hyperparameter Tuning: {'✓' if args.tune_hyperparams else '✗'}")
    
    # Line 842
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    if not os.path.exists(config_path):
        logger.error(f"Config not found: {config_path}")
        return

    with open(config_path) as f:
        config = json.load(f)

    # Initialize with performance optimizations
    model = CompletePricingModel(
        config_path, 
        use_deep_features=args.use_deep_features,
        performance_mode=args.performance_mode
    )

    # Load data
    logger.info("Loading data...")
    train_df = pd.read_csv(f"{config['dataset_path']}/train.csv")
    test_df = pd.read_csv(f"{config['dataset_path']}/test.csv")
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

    # Extract features
    train_processed = model.extract_features(train_df, is_train=True)
    test_processed = model.extract_features(test_df, is_train=False)

    # Extract advanced features
    logger.info("\n=== EXTRACTING ADVANCED FEATURES ===")
    
    if model.use_deep_features:
        # 1. Image Features (ResNet152)
        logger.info("Step 1/4: Extracting image features with ResNet152...")
        train_image_features = model.extract_image_features(train_processed)
        test_image_features = model.extract_image_features(test_processed)
        logger.info(f"Image features shape: {train_image_features.shape}")
        
        # Apply PCA to reduce image features
        logger.info("Applying PCA to image features...")
        train_image_features = model.image_pca.fit_transform(train_image_features)
        test_image_features = model.image_pca.transform(test_image_features)
        logger.info(f"Reduced image features shape: {train_image_features.shape}")
        
        # 2. Text Embeddings (Sentence-BERT with MPNet)
        logger.info("Step 2/4: Extracting text embeddings with Sentence-BERT...")
        train_text_embeddings = model.extract_text_embeddings(train_processed)
        test_text_embeddings = model.extract_text_embeddings(test_processed)
        logger.info(f"Text embeddings shape: {train_text_embeddings.shape}")
        
        # Apply dimensionality reduction to text embeddings
        logger.info("Applying SVD to text embeddings...")
        train_text_embeddings = model.text_pca.fit_transform(train_text_embeddings)
        test_text_embeddings = model.text_pca.transform(test_text_embeddings)
        logger.info(f"Reduced text embeddings shape: {train_text_embeddings.shape}")
    else:
        logger.info("Skipping deep learning features (lightweight mode)")
        train_image_features = np.zeros((len(train_processed), 0))
        test_image_features = np.zeros((len(test_processed), 0))
        train_text_embeddings = np.zeros((len(train_processed), 0))
        test_text_embeddings = np.zeros((len(test_processed), 0))
    
    # 3. TF-IDF Features
    logger.info("Extracting TF-IDF features...")
    train_tfidf_features = model.extract_tfidf_features(train_processed, is_train=True)
    test_tfidf_features = model.extract_tfidf_features(test_processed, is_train=False)
    logger.info(f"TF-IDF features shape: {train_tfidf_features.shape}")
    
    # Feature columns (now including target encoded features)
    feature_cols = [
        'text_length', 'word_count', 'avg_word_length', 'pack_quantity', 'weight_oz',
        'brand_encoded', 'unit_encoded', 'uppercase_count', 'digit_count', 'special_char_count',
        'pack_weight_interaction', 'text_pack_interaction', 'word_weight_interaction',
        'pack_quantity_squared', 'weight_oz_squared', 'text_length_log', 'word_count_log',
        'words_per_char', 'weight_per_pack', 'brand_target_encoded', 'unit_target_encoded'
    ]

    # Prepare features
    logger.info("Combining all features...")
    X_basic = train_processed[feature_cols].values
    y = train_processed['price'].values
    X_basic = model.imputer.fit_transform(X_basic)
    
    # Combine all features: basic + image + text embeddings + TF-IDF
    if model.use_deep_features:
        X = np.hstack([X_basic, train_image_features, train_text_embeddings, train_tfidf_features])
        logger.info(f"Final training feature shape: {X.shape}")
        logger.info(f"  - Basic features: {X_basic.shape[1]}")
        logger.info(f"  - Image features (PCA): {train_image_features.shape[1]}")
        logger.info(f"  - Text embeddings (SVD): {train_text_embeddings.shape[1]}")
        logger.info(f"  - TF-IDF features: {train_tfidf_features.shape[1]}")
    else:
        X = np.hstack([X_basic, train_tfidf_features])
        logger.info(f"Final training feature shape: {X.shape}")
        logger.info(f"  - Basic features: {X_basic.shape[1]}")
        logger.info(f"  - TF-IDF features: {train_tfidf_features.shape[1]}")

    # Handle outliers
    X, y = model.handle_outliers(X, y, z_threshold=3.0)

    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

    # Scale
    X_train = model.scaler.fit_transform(X_train)
    X_val = model.scaler.transform(X_val)

    # Train
    results = model.train_models(X_train, X_val, y_train, y_val, tune_hyperparams=args.tune_hyperparams)

    # Save
    model.save_model()

    # Performance Summary with timing
    logger.info("\n=== MODEL PERFORMANCE SUMMARY ===")
    for name, res in results.items():
        if 'error' not in res:
            train_time = res.get('train_time', 0)
            logger.info(f"{name.upper()}: MAE={res['MAE']:.4f}, RMSE={res['RMSE']:.4f}, R2={res['R2']:.4f}, SMAPE={res['SMAPE']:.2f}%, Time={train_time:.1f}s")

    # Predict
    logger.info("\n=== GENERATING PREDICTIONS ===")
    X_test_basic = test_processed[feature_cols].values
    X_test_basic = model.imputer.transform(X_test_basic)
    
    # Combine test features (all modalities)
    if model.use_deep_features:
        X_test = np.hstack([X_test_basic, test_image_features, test_text_embeddings, test_tfidf_features])
    else:
        X_test = np.hstack([X_test_basic, test_tfidf_features])
    logger.info(f"Final test feature shape: {X_test.shape}")
    
    X_test = model.scaler.transform(X_test)
    predictions = model.predict(X_test)

    # Save
    submission = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
    output_file = f"{config['dataset_path']}/complete_test_out.csv"
    submission.to_csv(output_file, index=False)

    logger.info(f"✓ Saved: {output_file}")
    logger.info(f"✓ Predictions: {len(submission)}")
    logger.info(f"✓ Price range: ${submission['price'].min():.2f} - ${submission['price'].max():.2f}")
    
    # Display timing and performance summary
    logger.info(model.get_timing_summary())
    
    # Clean up memory
    model.cleanup_memory()
    
    logger.info("🎉 PIPELINE COMPLETE!")


if __name__ == "__main__":
    main()
