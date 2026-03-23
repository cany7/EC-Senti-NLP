import os
import glob
import string
import chardet
import jieba
import pandas as pd
from typing import Set, Tuple
from src.config import CONFIG, logger

def initialize_vocab(dict_dir: str, stopwords_dir: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """Load custom brand names via YAML, e-commerce dicts, and stopwords."""
    brand_names = set(CONFIG.get('preprocessing', {}).get('custom_brands', []))
    
    ec_words = set()
    dict_files = glob.glob(os.path.join(dict_dir, '*.txt'))
    
    for dict_file in dict_files:
        with open(dict_file, 'rb') as f:
            encoding = chardet.detect(f.read())['encoding'] or 'utf-8'
        jieba.load_userdict(dict_file)
        
        with open(dict_file, 'r', encoding=encoding) as f:
            for line in f:
                ec_words.add(line.strip())
                
    ec_words.update(brand_names)
    
    stopwords = set()
    stop_files = glob.glob(os.path.join(stopwords_dir, '*.txt'))
    for stop_file in stop_files:
        with open(stop_file, 'rb') as f:
            encoding = chardet.detect(f.read())['encoding'] or 'utf-8'
            
        with open(stop_file, 'r', encoding=encoding) as f:
            for line in f:
                stopwords.add(line.strip())
                
    stopwords.update(string.digits)
    stopwords.update(string.punctuation)
    stopwords.update(string.whitespace)
    stopwords.update('。，、；：？！…—·ˉ¨''""々～‖∶＂＇｀｜〃〔〕〈〉《》「」『』．〖〗【】（）［］｛｝')
    
    whitelist = ec_words.intersection(stopwords)
    return ec_words, stopwords, whitelist

def clean_text(text: str, stopwords: Set[str], whitelist: Set[str]) -> str:
    """Tokenize and filter text."""
    if not isinstance(text, str):
        return ""
    
    seg_list = jieba.cut(text, cut_all=False)
    cleaned = [word.strip() for word in seg_list if word.strip() and (word not in stopwords or word in whitelist)]
    return " ".join(cleaned)

def run_preprocessing():
    """Main pipeline execution for preprocessing raw CSVs."""
    logger.info("Initializing Custom Dictionaries and General Stopwords...")
    ec_words, stopwords, whitelist = initialize_vocab(
        dict_dir=CONFIG['paths']['dict_usr'],
        stopwords_dir=CONFIG['paths']['dict_stop']
    )
    
    logger.info("Scanning for Raw Datasets...")
    raw_csv_pattern = os.path.join(CONFIG['paths']['data_raw'], '*.csv')
    matched_files = glob.glob(raw_csv_pattern)
    
    if not matched_files:
        logger.warning("No raw CSV files found. Ending Preprocessing execution.")
        return
        
    dfs = []
    for file_path in matched_files:
        with open(file_path, 'rb') as f:
            encoding = chardet.detect(f.read())['encoding'] or 'utf-8'
        dfs.append(pd.read_csv(file_path, encoding=encoding))
        
    if not dfs: return

    merged_df = pd.concat(dfs, ignore_index=True)
    merged_df.dropna(subset=['review', 'label'], inplace=True)
    
    logger.info(f"Executing deep cleaning on {len(merged_df)} targeted text sequences...")
    merged_df['processed_text'] = merged_df['review'].apply(
        lambda x: clean_text(x, stopwords, whitelist)
    )
    
    output_path = os.path.join(CONFIG['paths']['data_processed'], 'output.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    final_df = merged_df[['processed_text', 'label']]
    final_df.to_csv(output_path, encoding='utf-8-sig', index=False)
    logger.info(f"Successfully processed and archived {len(final_df)} structured data records into {output_path}.")

if __name__ == "__main__":
    run_preprocessing()
