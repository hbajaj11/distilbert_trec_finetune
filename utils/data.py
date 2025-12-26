from typing import Tuple, List
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding, DataCollatorForSeq2Seq
import os

def load_trec_dataset(local_path='data/trec'):
    """
    Load TREC dataset from local disk if available, else download and save locally.
    """
    if os.path.exists(local_path):
        print(f"Loading TREC dataset from local path: {local_path}")
        ds = load_from_disk(local_path)
    else:
        print("Local dataset not found. Downloading from Hugging Face...")
        ds = load_dataset('trec')
        os.makedirs(local_path, exist_ok=True)
        ds.save_to_disk(local_path)
        print(f"Dataset downloaded and saved to {local_path}")
    return ds


# def load_trec_dataset():
#     ds = load_dataset('trec')
#     ds.save_to_disk('data/trec')
#     return ds


def get_label_names(ds) -> list:
    # Use the correct column name for TREC coarse labels
    if 'coarse_label' in ds['train'].features:
        return ds['train'].features['coarse_label'].names
    else:
        raise KeyError("Expected 'coarse_label' column not found in dataset.")


def prepare_distilbert_data(model_name: str, max_seq_length: int = 128):
    ds = load_trec_dataset()
    print(f"Dataset: {ds}")
    print(f"Dataset content: {ds['train'][:5]}")
    labels = get_label_names(ds)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    def tokenize(batch):
        return tokenizer(batch['text'], truncation=True, padding=False, max_length=max_seq_length)
    tokenized = ds.map(tokenize, batched=True)
    tokenized = tokenized.rename_column('coarse_label', 'labels')
    tokenized.set_format(type='torch', columns=['input_ids','attention_mask','labels'])
    collator = DataCollatorWithPadding(tokenizer)
    print(f"Label names: {labels}")
    #print(f"Data: {tokenized['train'][:5]}")
    return tokenized['train'], tokenized['test'], labels, tokenizer, collator



def get_data(model_name: str, max_seq_length: int, generation_max_length: int):
    return prepare_distilbert_data(model_name, max_seq_length)

if __name__ == '__main__':
    get_data('distilbert','distilbert-base-uncased',256,8)
