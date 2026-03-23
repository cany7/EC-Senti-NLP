import os
import sys
import yaml
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
CONFIG_PATH = PROJECT_ROOT / "configs" / "params.yaml"

def setup_logger():
    """Configures a unified industrial-grade Logger"""
    logger = logging.getLogger("MacBERT_Pipeline")
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        # Precise logging format with timestamp and module level resolution
        formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] [%(module)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        
    return logger


def _validate_required_paths(config):
    required = ['data_raw', 'data_processed', 'data_split', 'data_embeddings', 'dict_usr', 'dict_stop', 'models_save']
    missing = [k for k in required if k not in config.get('paths', {})]
    if missing:
        raise KeyError(f"Missing required path config keys: {missing}")


def _apply_compatibility_migrations(config, logger_obj):
    models_cfg = config.setdefault('models', {})
    if 'xgboost' not in models_cfg and 'xgb' in models_cfg:
        models_cfg['xgboost'] = models_cfg['xgb']
        logger_obj.warning("Config migration: `models.xgb` detected, auto-mapped to `models.xgboost`.")

    training_cfg = config.setdefault('training', {})
    if 'seed' not in training_cfg:
        training_cfg['seed'] = config.get('project', {}).get('random_state', 42)
    training_cfg.setdefault('label_order', [-1, 0, 1])

def load_config(config_path=CONFIG_PATH):
    """Loads YAML configuration and resolves relative paths to absolute."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    _apply_compatibility_migrations(config, logging.getLogger("MacBERT_Pipeline"))
    _validate_required_paths(config)
        
    for key, path in config['paths'].items():
        if not os.path.isabs(path):
            config['paths'][key] = str(PROJECT_ROOT / path)
            
    return config

# Expose global CONFIG and Logger structures
CONFIG = load_config()
logger = setup_logger()
