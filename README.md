# MacBERT Sentiment Analysis: High-Imbalance Data Handling Framework

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![MacBERT](https://img.shields.io/badge/HuggingFace-MacBERT-orange)
![LLM](https://img.shields.io/badge/LLM-Qwen-blueviolet)
![Machine Learning](https://img.shields.io/badge/ML-XGBoost%20%7C%20SVM%20%7C%20BiLSTM-success)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

This repository constitutes a comprehensive ML / NLP pipeline for **sentiment analysis** on highly imbalanced short-text datasets from Chinese e-commerce environments. The framework combines **MacBERT** feature extraction with hybrid downstream classifiers (**XGBoost, SVM, Classifier, BiLSTM**) and **LLM** data augmentation.

## Key Research & Engineering Strengths

- **Leakage-Safe Data Flow**: The pipeline enforces a stratified *Train/Val/Test* split (**65% / 20% / 15%**) before model fitting. LLM augmentation and bootstrap oversampling are applied only to the training split.
- **High-Concurrency LLM Synthetic Augmentation & Bootstrap**: Addresses extreme class imbalance (raw negative/neutral reviews accounted for ~1%) by hooking into OpenAI-formatted gateways (using `Qwen-Plus`) with asynchronous multi-threading, combined with Bootstrap oversampling that brought minority distributions up to **~5%** of the curated training set.
- **Dual-Dimension Feature Extraction (`hfl/chinese-macbert-base`)**: 
  - Extracts 1D `pooler_output` (768-D) for tabular machine learning backends (XGBoost, SVM).
  - Extracts 3D `last_hidden_state` sequence tensors (Batch × 128 × 768) for sequential temporal models (BiLSTM).
  - All vectors are serialized into zero-compression, memory-mapped `HDF5` structures for optimal I/O speed.
- **Ensemble Downstream Adapters**:
  - **BERT-XGBoost**: Uses PCA (default 100-D), `RandomizedSearchCV`, class-weighted training, and validation-based early stopping.
  - **BERT-Classifier**: Uses weighted **Focal Loss** ($\gamma=4.0$), AdamW, and cosine learning-rate decay.
  - **BERT-SVM**: Uses RBF kernel with balanced class weights.
- **Reproducible Training Protocol**:
  - Global random seed is centralized in YAML config.
  - Raw labels follow `-1/0/1` and are encoded to `0/1/2` during training, then decoded for final reporting.
  - Train outputs are persisted to `models_output/` with model files, label encoder, and metadata (including metrics and selected parameters).
- **Enterprise-Grade Code Design**: Features lazy-loading of heavy ML frameworks (`TensorFlow`, `XGBoost`) to prevent memory pollution, unified YAML configuration management, and a centralized `argparse` execution orchestrator.

## Dataset & Performance Highlights

The pipeline was benchmarked on 10,430 e-commerce mobile phone reviews (Apple, Huawei, Xiaomi, OPPO, Vivo), manually labeled and processed using custom Jieba e-commerce dictionaries.

| Model | Accuracy | Macro F1 | Weighted F1 | Macro AUC | Key Technique |
|-------|----------|----------|-------------|-----------|---------------|
| **BERT-XGBoost** | **98.02%** | 0.98 | **0.58** | **0.970** | RandomizedSearchCV, PCA (100-D) |
| **BERT-Classifier** | 97.31% | 0.98 | 0.58 | 0.955 | Weighted Focal Loss, Cosine Decay |
| **BERT-SVM** | 93.09% | 0.95 | 0.52 | 0.940 | RBF Kernel, Balanced Weights |


### BERT-XGBoost Performance Diagnostics
As the highest accuracy performer (**98.02%**), below is the definitive Confusion Matrix and ROC Curve for the XGBoost ensemble on test splits.

<div align="center">
  <img src="images/BERT-XGBoost confusion matrix.jpg" alt="BERT-XGBoost Confusion Matrix" style="height: 350px; width: auto; object-fit: contain; margin-right: 15px;" />
  <img src="images/BERT-XGBoost ROC curve.jpg" alt="BERT-XGBoost ROC Curve" style="height: 350px; width: auto; object-fit: contain;" />
</div>

> **Note**: Comprehensive evaluation charts (ROC & Confusion Matrices) for all architectures (including BERT-Classifier and BERT-SVM endpoints) are accessible in the [`images/`](images/) directory.

## Hyperparameter Optimization & Class Imbalance Handling

To combat the severe class imbalance (where positive reviews vastly outnumber negative/neutral ones) and stabilize learning on the MacBERT embeddings, distinct optimization patterns were engineered for each backend:

### 1. BERT-XGBoost (RandomizedSearchCV + PCA)
- **Dimensionality Reduction**: Condenses 768-D embeddings into **100 dimensions** by default.
- **Tuning**: Uses configurable `RandomizedSearchCV` (default 20 iterations, 3-fold CV).
- **Adopted Parameters (defaults in YAML)**:
  - `max_depth`: 5, `min_child_weight`: 1, `max_delta_step`: 5
  - `learning_rate`: 0.2, `n_estimators`: 300, `early_stopping_rounds`: 20
  - `subsample`: 0.7, `colsample_bytree`: 0.6, `reg_lambda`: 1.0
  - **Class Weights** (Neg/Neu/Pos): `8.68` / `8.95` / `0.36`

### 2. BERT-Classifier (Empirical Neural Network Tuning)
- **Focal Loss ($\gamma=4.0$)**: Substituted standard Cross-Entropy with a heavily parameterized Focal Loss to disproportionately penalize the network for misclassifying minority instances.
- **Adopted Parameters**:
  - **Layering**: 128 Hidden units (GELU), with an aggressive `Dropout` of 0.4.
  - **Optimization**: AdamW (`Initial LR`: 3e-5 $\rightarrow$ `Min LR`: 1e-6 via Cosine Decay).
  - **Class Weights** (Neg/Neu/Pos): `8.68` / `8.95` / `0.36` (configurable in YAML).

### 3. BERT-SVM (RBF Space Generalization)
- **Mapping**: Leveraged the Radial Basis Function (RBF) kernel to parse nonlinear embedding correlations into separable high-dimensional planes.
- **Adopted Parameters**:
  - `Kernel`: RBF (`gamma`: 'scale'), `C` (Regularization): 1.0
  - `class_weight`: 'balanced', `probability`: True (for downstream confidence inferences).

## Layout

```text
macbert-sentiment-analysis/
├── configs/                    # Completely drives behavior parameters & external hooks using YAML
├── data/                       # Structured IO Data Flows (Locally Git-Ignored)
│   ├── raw/ & processed/       # Dirty vs. Clean segmented mappings
│   ├── split/                  # Leakage-Free boundaries
│   └── embeddings/             # Extracted continuous vectors (HDF5)
├── dict/                       # Jieba generic and targeted user-driven domain dicts
├── src/                        
│   ├── data_augment.py         # Advanced API LLM Synthetic Generators & Bootstrap Handling
│   ├── extract_features.py     # Dual-Dimension MacBERT logic abstraction
│   ├── models/                 # Lazy-loaded classifiers (BiLSTM, XGBoost, SVM) & utils
│   └── train.py                # Hyper-parameter driven endpoint ML Orchestrator
├── main.py                     # Unified CLI Entry Point
...
```

## How to execute
Configure runtime behavior in `configs/params.yaml` (paths, seeds, class weights, and model hyperparameters). Ensure your API key and base URL are valid before running augmentation.

```bash
pip install -r requirements.txt

# Run the entire pipeline end-to-end
python main.py --step all --model xgboost

# Or run specific modules
python main.py --step preprocess
python main.py --step augment
python main.py --step extract
python main.py --step train --model bilstm
```

### Training Outputs

Each training run saves artifacts to `models_output/<model_type>/`:

- `model_*.h5` for deep models or `model_bundle_*.pkl` for classical models
- `label_encoder_*.pkl` for label mapping (`-1/0/1` <-> `0/1/2`)
- `metadata_*.json` for run metrics and selected/tuned parameters

## Core Dependencies & References

*The following primary engineering packages govern the mathematical logic and pipeline orchestration of this project:*

- [`chardet`](https://github.com/chardet/chardet): Used in preprocessing for robust automatic character encoding detection when reading diverse and noisy e-commerce dictionaries.
- [`h5py`](https://github.com/h5py/h5py): Provides optimized, memory-mapped storage for the massive dimensionality of extracted dual-dimension MacBERT vectors.
- [`jieba`](https://github.com/fxsjy/jieba): Powers the foundational NLP tokenization pipeline, accurately parsing semantic boundaries in complex Chinese internet slang through custom domain dictionaries.
- [`numpy`](https://github.com/numpy/numpy): Supports core numerical matrix operations, thresholding limits, and array manipulations across mathematical models.
- [`openai`](https://github.com/openai/openai-python): Standardized generic network client handling the asynchronous LLM (`Qwen-Plus`) backend communication and synthetic data generation.
- [`pandas`](https://github.com/pandas-dev/pandas): Administers primary DataFrame lifecycles, dataset mappings, and highly-scalable CSV processing.
- [`pyyaml`](https://github.com/yaml/pyyaml): Binds the unified configuration management system (`configs/params.yaml`) seamlessly to the Python runtime.
- [`scikit-learn`](https://github.com/scikit-learn/scikit-learn): Deploys Support Vector Machines (SVM), Principal Component Analysis (PCA) algorithms, Stratified sample splits, and statistical classification metrics (F1, AUC, Confusion Matrices).
- [`tensorflow`](https://github.com/tensorflow/tensorflow): Provides the high-performance Keras ecosystem defining backend Neural Network logic for the custom BERT-Classifier (Focal Loss) and temporal BERT-BiLSTM architecture.
- [`torch`](https://github.com/pytorch/pytorch): Leveraged as the foundational compute framework executing the localized instances of the HuggingFace transformers feature extractions natively on PyTorch tensors.
- [`transformers`](https://github.com/huggingface/transformers): Houses the pre-trained `hfl/chinese-macbert-base` model algorithms and handles contextual Tokenizer routines.
- [`xgboost`](https://github.com/dmlc/xgboost): Serves as the primary tabular ensemble predictor maximizing metric performance on extracted 1D embeddings via hyperparameter-optimized decision trees.

## License

This project is licensed under the **MIT License**.
