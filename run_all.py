import os
from config import TrainConfig
from utils.data import get_data
from strategies.head_only import HeadOnlyFineTuner
from strategies.last_k import LastKFineTuner
from strategies.lora import LoraFineTuner


def main():
    # ------------------------------
    # Hardcoded configuration
    # ------------------------------
    #ARCH = 'distilbert'  # Options: 'distilbert' or 't5'
    
    
    #Possible model id 'distilbert-base-uncased'  # or 't5-small'
    # IF model is downloaded and stored locally using following command then path can be provided
    # python trec_finetune/models/download_base.py --arch distilbert \
    #   --model_name distilbert-base-uncased \
    #   --save_dir trec_finetune/models/base/distilbert-base-uncased

    #MODEL_NAME = 'trec_finetune/models/base/distilbert-base-uncased'  # Local path or HF model id
    MODEL_NAME = 'distilbert-base-uncased'
    OUTPUT_ROOT = 'trec_finetune/outputs/distilbert'

    # EPOCHS = 4
    # BATCH_SIZE = 16
    # LR = 2e-5
    LAST_K = 2
    MAX_SEQ_LENGTH = 256
    GENERATION_MAX_LENGTH = 8  # used for T5 label generation

    # Build training configuration dataclass
    head_only_cfg = TrainConfig(
        epochs=8,
        batch_size=32,
        learning_rate=1e-3,
        max_seq_length=256,
    )

    last_k_cfg = TrainConfig(
        epochs=4,
        batch_size=16,
        learning_rate=2e-5,
        last_k=2,
        max_seq_length=256,
    )

    # Build training configuration dataclass
    lora_cfg = TrainConfig(
        epochs=4,
        batch_size=16,
        learning_rate=2e-5,
        max_seq_length=256,
    )

    # ------------------------------
    # Data & tokenizer
    # ------------------------------
    train_ds, eval_ds, label_names, tokenizer, collator = get_data(MODEL_NAME, MAX_SEQ_LENGTH, GENERATION_MAX_LENGTH)
   
    # ------------------------------
    # 1) Head-only fine-tuning
    # ------------------------------
    out_head = os.path.join(OUTPUT_ROOT, 'head_only')
    os.makedirs(out_head, exist_ok=True)

    head = HeadOnlyFineTuner(
        MODEL_NAME, label_names, tokenizer, collator,
        train_ds, eval_ds, head_only_cfg, out_head
    )
    res_head = head.train()
    print(
        f"[HEAD-ONLY] time_sec={res_head.train_time_sec:.2f} "
        f"acc={res_head.metrics['accuracy']:.4f} "
        f"macro_f1={res_head.metrics['macro_f1']:.4f}"
    )

    # ------------------------------
    # 2) Last-k layers fine-tuning
    # ------------------------------
    out_lastk = os.path.join(OUTPUT_ROOT, f'last_k_{LAST_K}')
    os.makedirs(out_lastk, exist_ok=True)

    lastk = LastKFineTuner(
        MODEL_NAME, label_names, tokenizer, collator,
        train_ds, eval_ds, last_k_cfg, out_lastk, last_k=LAST_K
    )
    res_lastk = lastk.train()
    print(
        f"[LAST-K={LAST_K}] time_sec={res_lastk.train_time_sec:.2f} "
        f"acc={res_lastk.metrics['accuracy']:.4f} "
        f"macro_f1={res_lastk.metrics['macro_f1']:.4f}"
    )

    # ------------------------------
    # 3) LoRA fine-tuning (PEFT)
    # ------------------------------
    out_lora = os.path.join(OUTPUT_ROOT, 'lora')
    os.makedirs(out_lora, exist_ok=True)

    lora = LoraFineTuner(
        MODEL_NAME, label_names, tokenizer, collator,
        train_ds, eval_ds, lora_cfg, out_lora
    )
    res_lora = lora.train()
    print(
        f"[LORA] time_sec={res_lora.train_time_sec:.2f} "
        f"acc={res_lora.metrics['accuracy']:.4f} "
        f"macro_f1={res_lora.metrics['macro_f1']:.4f}"
    )

    from tabulate import tabulate

    # Build table rows
    rows = [
        [
            "Head Only",
            f"{res_head.train_time_sec:.2f}",
            f"{res_head.metrics['accuracy']:.4f}",
            f"{res_head.metrics['macro_f1']:.4f}"
        ],
        [
            "Last K Layers",
            f"{res_lastk.train_time_sec:.2f}",
            f"{res_lastk.metrics['accuracy']:.4f}",
            f"{res_lastk.metrics['macro_f1']:.4f}"
        ],
        [
            "PEFT LoRA",
            f"{res_lora.train_time_sec:.2f}",
            f"{res_lora.metrics['accuracy']:.4f}",
            f"{res_lora.metrics['macro_f1']:.4f}"
        ]
    ]

    # Table headers
    headers = ["Fine-tuning Type", "Time (sec)", "Accuracy", "Macro F1"]

    # Print as table
    print("\n=== Fine-tuning Comparative Results ===\n")
    print(tabulate(rows, headers=headers, tablefmt="github"))



if __name__ == '__main__':
    main()
