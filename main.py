"""
MacBERT Sentiment Analysis Pipeline
Unified Engineering Entry Point
"""
import argparse
import sys
from src.config import CONFIG, logger

def main():
    parser = argparse.ArgumentParser(description="End-to-End Orchestrator for MacBERT Sentiment Pipeline")
    parser.add_argument('--step', type=str, choices=['preprocess', 'augment', 'extract', 'train', 'all'],
                        default='all', help="Execution mode (Select a specific module or 'all').")
    parser.add_argument('--model', type=str, default='xgboost', 
                        choices=['xgboost', 'svm', 'classifier', 'bilstm'], 
                        help="Downstream architecture if training.")
    args = parser.parse_args()

    logger.info(f"Triggering Pipeline [{CONFIG['project']['name']}] with parameter: --step {args.step.upper()}")
    
    if args.step in ['preprocess', 'all']:
        from src.preprocess import run_preprocessing
        run_preprocessing()
        
    if args.step in ['augment', 'all']:
        from src.data_augment import run_augmentation
        run_augmentation()
        
    if args.step in ['extract', 'all']:
        from src.extract_features import run_feature_extraction
        run_feature_extraction()
        
    if args.step in ['train', 'all']:
        from src.train import run_training
        run_training(model_type=args.model)
        
    logger.info("Pipeline Execution Lifecycle correctly terminated.")

if __name__ == "__main__":
    main()
