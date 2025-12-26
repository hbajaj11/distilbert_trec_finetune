from dataclasses import dataclass

@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.1
    logging_steps: int = 100
    save_total_limit: int = 2
    seed: int = 42
    fp16: bool = False
    eval_steps: int = 200
    max_seq_length: int = 128
    generation_max_length: int = 8
    last_k: int = 2    
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: tuple = ("q_lin", "v_lin")  # Default for DistilBERT
