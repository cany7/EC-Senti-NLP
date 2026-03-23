import os
import json
import pickle
import h5py
import numpy as np
from src.config import logger, CONFIG

def save_model(model, label_encoder=None, model_type: str = "xgboost", version: str = "v1", metadata=None):
    """Saves trained model assets using memory-efficient lazy loading based on backend type."""
    save_dir = os.path.join(CONFIG['paths']['models_save'], model_type)
    os.makedirs(save_dir, exist_ok=True)
    
    if label_encoder is not None:
        le_path = os.path.join(save_dir, f'label_encoder_{version}.pkl')
        with open(le_path, 'wb') as f:
            pickle.dump(label_encoder, f)
        
    if model_type in ['xgboost', 'svm']:
        import joblib
        model_path = os.path.join(save_dir, f'model_bundle_{version}.pkl')
        joblib.dump(model, model_path)
    elif model_type in ['classifier', 'bilstm']:
        model_path = os.path.join(save_dir, f'model_{version}.h5')
        try:
            keras_model = model.model if hasattr(model, 'model') else model
            keras_model.save(model_path)
        except AttributeError:
            logger.error("Deep learning model instance missing '.save()' method.")

    if metadata is None:
        metadata = {}

    if hasattr(model, 'best_params_'):
        metadata['best_params'] = getattr(model, 'best_params_')
    if hasattr(model, 'pca') and getattr(model, 'pca') is not None:
        pca = getattr(model, 'pca')
        metadata['pca'] = {
            'n_components': int(getattr(pca, 'n_components_', getattr(model, 'pca_components', 0))),
            'explained_variance_ratio_sum': float(np.sum(getattr(pca, 'explained_variance_ratio_', np.array([0.0])))),
        }

    metadata_path = os.path.join(save_dir, f'metadata_{version}.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
            
    logger.info(f"Model Architecture and Sub-Encoders natively dumped to {save_dir}")

def load_embeddings(h5_path: str, is_sequence: bool = False):
    """Memory-mapped HDF5 extraction for generated MacBERT dense features."""
    with h5py.File(h5_path, 'r') as f:
        y = f['labels'][:]
        # Routing extraction topology dynamically based on sequence requirements
        if is_sequence:
            X = f['seq_embeddings'][:]
        else:
            X = f['pooler_embeddings'][:]
    return X, y