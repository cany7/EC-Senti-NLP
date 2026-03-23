"""
Unified Training Script for MacBERT Sentiment Classifiers
"""
import os
import random
import argparse
import numpy as np
from src.config import CONFIG, logger


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def build_class_weight_mapping(y_train_raw, label_encoder):
    from sklearn.utils.class_weight import compute_class_weight

    cfg_weights = CONFIG.get('training', {}).get('class_weights', {})
    if cfg_weights:
        class_weights = {}
        for raw_label, weight in cfg_weights.items():
            encoded = int(label_encoder.transform([int(raw_label)])[0])
            class_weights[encoded] = float(weight)
        return class_weights

    y_train_encoded = label_encoder.transform(y_train_raw)
    classes = np.unique(y_train_encoded)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train_encoded)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def to_sample_weight(y_encoded, class_weight):
    return np.array([class_weight[int(v)] for v in y_encoded], dtype=np.float32)

def parse_args():
    parser = argparse.ArgumentParser(description="Train MacBERT Downstream Classifier")
    parser.add_argument('--model', type=str, default='xgboost', 
                        choices=['xgboost', 'svm', 'classifier', 'bilstm'],
                        help="Model type to train")
    return parser.parse_args()

def run_training(model_type=None):
    if model_type is None:
        try:
            args = parse_args()
            model_type = args.model
        except SystemExit:
            model_type = 'xgboost'
            
    logger.info(f"Initializing Downstream Train Sequence for Endpoint: {model_type.upper()}")

    seed = int(CONFIG.get('training', {}).get('seed', CONFIG['project'].get('random_state', 42)))
    set_global_seed(seed)
    
    try:
        from src.models.classifiers import create_model
        from src.models.utils import load_embeddings, save_model
    except ImportError as e:
        logger.error(f"Dependency Import Failed within Classifiers submodule: {e}")
        raise
    
    train_h5 = os.path.join(CONFIG['paths']['data_embeddings'], 'train_embeddings.h5')
    val_h5 = os.path.join(CONFIG['paths']['data_embeddings'], 'val_embeddings.h5')
    test_h5 = os.path.join(CONFIG['paths']['data_embeddings'], 'test_embeddings.h5')
    
    required_h5 = [train_h5, val_h5, test_h5]
    missing = [p for p in required_h5 if not os.path.exists(p)]
    if missing:
        logger.error(f"Missing embedding assets: {missing}")
        raise FileNotFoundError("Missing critical embedding assets. Ensure feature extraction builds train/val/test HDF5 files.")
        
    logger.info("Mounting HDF5 MacBERT Vector Matrix into active memory block...")

    needs_sequence = (model_type == 'bilstm')
    X_train, y_train_raw = load_embeddings(train_h5, is_sequence=needs_sequence)
    X_val, y_val_raw = load_embeddings(val_h5, is_sequence=needs_sequence)
    X_test, y_test_raw = load_embeddings(test_h5, is_sequence=needs_sequence)
    y_train_raw = y_train_raw.astype(int)
    y_val_raw = y_val_raw.astype(int)
    y_test_raw = y_test_raw.astype(int)

    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    label_order = np.array(CONFIG.get('training', {}).get('label_order', [-1, 0, 1]))
    label_encoder.fit(label_order)

    y_train = label_encoder.transform(y_train_raw)
    y_val = label_encoder.transform(y_val_raw)
    y_test = label_encoder.transform(y_test_raw)

    class_weight = build_class_weight_mapping(y_train_raw, label_encoder)
    sample_weight = to_sample_weight(y_train, class_weight)
    
    logger.info(f"Architecting {model_type.upper()} mapping topology using YAML structural Hyperparameters...")
    model_params = CONFIG['models'].get(model_type, {})
    if model_type in ['classifier', 'bilstm']:
        model_params['epochs'] = CONFIG.get('training', {}).get('epochs', {}).get(model_type, model_params.get('epochs'))
    model = create_model(model_type, **model_params)
    
    logger.info(f"Initiating fit over scaled topology... Please check system load as processing is compute-bound.")
    
    try:
        train_kwargs = {
            'X_val': X_val,
            'y_val': y_val,
            'seed': seed,
        }
        if model_type in ['xgboost', 'svm']:
            train_kwargs['sample_weight'] = sample_weight
        if model_type in ['classifier', 'bilstm']:
            train_kwargs['class_weight'] = class_weight

        model.train(X_train, y_train, **train_kwargs)
        logger.info(f"Training parameters for {model_type.upper()} fitted successfully.")
        
        y_pred_encoded, _ = model.predict(X_test)
        y_pred = label_encoder.inverse_transform(y_pred_encoded.astype(int))
        y_test_eval = y_test_raw
        
        from sklearn.metrics import accuracy_score, classification_report, f1_score
        acc = accuracy_score(y_test_eval, y_pred)
        macro_f1 = f1_score(y_test_eval, y_pred, average='macro')
        weighted_f1 = f1_score(y_test_eval, y_pred, average='weighted')

        metadata = {
            'model_type': model_type,
            'seed': seed,
            'class_weight_encoded': class_weight,
            'label_order_raw': label_order.tolist(),
            'metrics': {
                'accuracy': float(acc),
                'macro_f1': float(macro_f1),
                'weighted_f1': float(weighted_f1),
            }
        }
        save_model(
            model=model,
            label_encoder=label_encoder,
            model_type=model_type,
            version=f"v{CONFIG['project'].get('version', '1.0')}",
            metadata=metadata,
        )
        
        logger.info(f"Blind Test Evaluation successfully completed:")
        logger.info(f"==========================================")
        logger.info(f" >> Test Accuracy :  {acc:.4f}")
        logger.info(f" >> Macro F1 :  {macro_f1:.4f}")
        logger.info(f" >> Weighted F1 :  {weighted_f1:.4f}")
        logger.info(f" >> Classification Block :\n {classification_report(y_test_eval, y_pred, digits=4)}")
        logger.info(f"==========================================")
        
    except Exception as e:
        logger.error(f"Execution Halted during structural fitting or evaluation: {e}")
        raise

if __name__ == "__main__":
    run_training()
