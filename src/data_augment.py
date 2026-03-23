import os
import time
import pandas as pd
from openai import OpenAI
from sklearn.model_selection import train_test_split
from collections import Counter
from typing import Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.config import CONFIG, logger

# Configure OpenAI standard client (supports OpenRouter, OpenAI, SiliconFlow, etc.)
client = OpenAI(
    api_key=CONFIG['data_augmentation'].get('openai_api_key', 'dummy_key'),
    base_url=CONFIG['data_augmentation'].get('openai_base_url', 'https://api.openai.com/v1')
)

def call_llm_for_augmentation(text: str, max_retries=3) -> str:
    """
    High-quality augmentation pipeline invoking Qwen3 via standard OpenAI API formatting.
    Features robust exception handling and exponential backoff to prevent concurrency failures under high throughput.
    """
    prompt_text = (
        f"Please act as an expert e-commerce sentiment analyst. Maintain the original sentiment polarity (positive/neutral/negative) and core complaints of the following mobile phone review,"
        f"Rewrite or expand it diversely with synonymous expressions, keeping the length within 80%~120% of the original sentence.\n"
        f"Output only the final rewritten text directly, without any extraneous commentary:\n{text}"
    )
    
    # Industrial-standard retry logic
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=CONFIG['data_augmentation']['llm_model'],
                messages=[
                    {"role": "system", "content": "You are an accurate and professional NLP corpus augmentation assistant."},
                    {"role": "user", "content": prompt_text}
                ],
                temperature=0.7,
                max_tokens=150
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"LLM API request failed (Attempt {attempt+1}/{max_retries}): {e}")
            time.sleep(2 ** attempt)  # Exponential backoff retry
            
    logger.error(f"LLM augmentation failed, reached max retries. Reverting to original. Text: {text[:10]}...")
    return text

def apply_llm_augmentation(df_train: pd.DataFrame) -> pd.DataFrame:
    """Triggers specific Qwen3-based data augmentation on minority classes within the training split, strictly preventing data leakage."""
    logger.info("Applying LLM Augmentation (OpenAI API Format -> Qwen3) on Training Set minorities...")
    minority_classes = CONFIG['data_augmentation']['minority_classes']
    
    augmented_rows = []
    max_workers = 10  # Industrial-grade high-concurrency rate limit
    
    for label in minority_classes:
        minority_data = df_train[df_train['label'] == label]
        logger.info(f"  -> Discovered {len(minority_data)} samples for label {label}. Spawning {max_workers} async workers...")
        
        # Utilize parallel thread pool for rapid API consumption 
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_row = {
                executor.submit(call_llm_for_augmentation, row['processed_text']): row 
                for _, row in minority_data.iterrows()
            }
            
            for future in as_completed(future_to_row):
                try:
                    aug_text = future.result()
                    augmented_rows.append({'processed_text': aug_text, 'label': label})
                except Exception as exc:
                    logger.error(f"Concurrent thread execution encountered an exception: {exc}")
            
    if augmented_rows:
        aug_df = pd.DataFrame(augmented_rows)
        df_train = pd.concat([df_train, aug_df], ignore_index=True)
        logger.info(f"Successfully generated & merged {len(aug_df)} new synthetic minority samples via LLM.")
        
    return df_train

def bootstrap_oversample(df_train: pd.DataFrame, target_ratios: Dict[str, float]) -> pd.DataFrame:
    """Executes Bootstrap proportional oversampling against the majority class volume."""
    logger.info("Applying Bootstrap Oversampling to balance class hierarchy...")
    y = df_train['label'].values
    class_counts = Counter(y)
    majority_class = max(class_counts, key=class_counts.get)
    majority_count = class_counts[majority_class]
    
    random_state = CONFIG['project']['random_state']
    
    resampled_dfs = []
    for label in class_counts.keys():
        class_data = df_train[df_train['label'] == label]
        target_ratio = float(target_ratios.get(str(label), 1.0))
        target_size = int(majority_count * target_ratio)
        
        if len(class_data) < target_size:
            resampled = class_data.sample(n=target_size, replace=True, random_state=random_state)
        else:
            resampled = class_data
            
        resampled_dfs.append(resampled)
        
    balanced_df = pd.concat(resampled_dfs).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return balanced_df

def run_augmentation():
    """Main pipeline execution node: Strictly safe split -> Augment -> Sample -> Persist"""
    input_file = os.path.join(CONFIG['paths']['data_processed'], 'output.csv')
    if not os.path.exists(input_file):
        logger.warning(f"File {input_file} not found. Terminating data split and augmentation sequence.")
        return
        
    df = pd.read_csv(input_file, encoding='utf-8-sig')
    df = df.dropna(subset=['processed_text', 'label'])
    
    logger.info("Executing strict Stratified Train/Val/Test Split (Preventing Data Leakage)...")
    random_state = CONFIG['project']['random_state']
    
    # Strict first step: slice 85% Train and 15% Test
    df_temp, df_test = train_test_split(df, test_size=0.15, stratify=df['label'], random_state=random_state)
    # Sub-split the 85% to allocate an effective 20% for Validation
    test_val_ratio = 0.20 / (1 - 0.15)
    df_train, df_val = train_test_split(df_temp, test_size=test_val_ratio, stratify=df_temp['label'], random_state=random_state)
    
    # Trigger expensive Qwen3 API calls Exclusively on Train set
    df_train_augmented = apply_llm_augmentation(df_train)
    
    # Finally implement proportional strong sampling (Bootstrap)
    target_ratios = CONFIG['data_augmentation']['bootstrap_target_ratios']
    df_train_balanced = bootstrap_oversample(df_train_augmented, target_ratios)
    
    output_dir = CONFIG['paths']['data_split']
    os.makedirs(output_dir, exist_ok=True)
    
    df_train_balanced.to_csv(os.path.join(output_dir, 'train.csv'), index=False, encoding='utf-8-sig')
    df_val.to_csv(os.path.join(output_dir, 'val.csv'), index=False, encoding='utf-8-sig')
    df_test.to_csv(os.path.join(output_dir, 'test.csv'), index=False, encoding='utf-8-sig')
    
    logger.info("Split and Augmentation Phase completed securely.")
    logger.info(f"Final Train Set Label Distribution: {Counter(df_train_balanced['label'])}")

if __name__ == "__main__":
    run_augmentation()
