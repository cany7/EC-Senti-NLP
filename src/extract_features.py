import os
import h5py
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from transformers import AutoTokenizer, AutoModel
from src.config import CONFIG, logger

def encode_texts(texts, tokenizer, model, max_length=128, batch_size=64, device='cuda'):
    """Generate both Pooled and Sequential MacBERT embeddings via PyTorch."""
    model = model.to(device)
    model.eval()
    pooler_list = []
    seq_list = []
    
    logger.info(f"Proceeding to dual-encode {len(texts)} contextual segments via transformer node on {device}...")
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        encoded = tokenizer(
            batch_texts,
            is_split_into_words=True,
            padding='max_length',  # Padding to max_length ensures uniform 3D tensors
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        with torch.no_grad():
            outputs = model(
                input_ids=encoded['input_ids'].to(device),
                attention_mask=encoded['attention_mask'].to(device)
            )
            
        # 2D Tabular Feature [batch, 768] mapped for Trees/MLP
        pooler_list.append(outputs.pooler_output.cpu().numpy())
        
        # 3D Sequence Tensor [batch, max_len, 768] mapped for temporal RNN/LSTM
        seq_list.append(outputs.last_hidden_state.cpu().numpy())
        
        if device == 'cuda':
            torch.cuda.empty_cache()
            
    return np.vstack(pooler_list), np.vstack(seq_list)

def run_feature_extraction():
    """Main pipeline execution for Deep Feature Extraction via MacBERT."""
    input_folder = CONFIG['paths']['data_split']
    output_folder = CONFIG['paths']['data_embeddings']
    os.makedirs(output_folder, exist_ok=True)
    
    if not os.path.exists(input_folder):
        logger.error(f"Data/Split pipeline directory missing at {input_folder}.")
        raise FileNotFoundError(f"Missing Source Sub-Directory: {input_folder}")
        
    csv_files = [f for f in os.listdir(input_folder) if f.endswith('.csv')]
    if not csv_files:
        logger.warning("No valid split datasets found. Terminating extraction gracefully.")
        return
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Initializing Contextual Transformer (`hfl/chinese-macbert-base`) bounded to {device}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained('hfl/chinese-macbert-base')
        model = AutoModel.from_pretrained('hfl/chinese-macbert-base')
    except Exception as e:
        logger.error(f"Failed to fetch HuggingFace Engine: {e}")
        raise
        
    logger.info("Engine successfully synchronized. Linking Mapping Functions for Dual HDF5 Serialization.")
    
    for csv_file in csv_files:
        input_path = os.path.join(input_folder, csv_file)
        
        df = pd.read_csv(input_path, encoding='utf-8-sig')
        texts = [str(text).split() for text in df['processed_text'].tolist()]
        labels = df['label'].values
        
        # Extract both dimensions simultaneously
        pooler_emb, seq_emb = encode_texts(texts, tokenizer, model, max_length=128, device=device)
        
        output_path = os.path.join(output_folder, f"{os.path.splitext(csv_file)[0]}_embeddings.h5")
        with h5py.File(output_path, 'w') as f:
            f.create_dataset('pooler_embeddings', data=pooler_emb)
            f.create_dataset('seq_embeddings', data=seq_emb)
            f.create_dataset('labels', data=labels)
            f.attrs['num_samples'] = len(texts)
            f.attrs['embedding_dim'] = 768
            f.attrs['max_sequence_length'] = 128
            f.attrs['creation_date'] = str(datetime.now())
        
        logger.info(f"  -> Generated and compressed Dual-Dimension vectors to {output_path}")

if __name__ == "__main__":
    run_feature_extraction()
