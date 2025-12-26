import time
from typing import Dict
from dataclasses import dataclass
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM, Trainer, TrainingArguments)
from utils.eval import eval_distilbert_logits
from peft import (LoraConfig, TaskType, get_peft_model)

@dataclass
class LoraResult:
    metrics: Dict[str, float]
    train_time_sec: float
    output_dir: str

class LoraFineTuner:
    def __init__(self, model_name: str, label_names, tokenizer, collator, train_dataset, eval_dataset, train_config, output_dir: str):
        
        self.model_name = model_name
        self.label_names = label_names
        self.num_labels = len(label_names)
        self.tokenizer = tokenizer
        self.collator = collator
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.train_config = train_config
        self.output_dir = output_dir
        
         # ✅ LoRA configuration from TrainConfig
        peft_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=self.train_config.lora_r,
            lora_alpha=self.train_config.lora_alpha,
            lora_dropout=self.train_config.lora_dropout,
            target_modules=list(self.train_config.lora_target_modules),
        )


        config = AutoConfig.from_pretrained(model_name, num_labels=self.num_labels)
        base = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
        peft_cfg = LoraConfig(task_type=TaskType.SEQ_CLS,
                                r=self.train_config.lora_r,
                                lora_alpha=self.train_config.lora_alpha,
                                lora_dropout=self.train_config.lora_dropout,
                                target_modules=['q_lin','v_lin'])
        self.model = get_peft_model(base, peft_cfg)

    def train(self) -> LoraResult:
        args = TrainingArguments(output_dir=self.output_dir, num_train_epochs=self.train_config.epochs,
                                 per_device_train_batch_size=self.train_config.batch_size,
                                 per_device_eval_batch_size=self.train_config.batch_size,
                                 learning_rate=self.train_config.learning_rate,
                                 weight_decay=self.train_config.weight_decay,
                                 eval_strategy='epoch', save_strategy='epoch',
                                 save_total_limit=self.train_config.save_total_limit,
                                 logging_steps=self.train_config.logging_steps,
                                 seed=self.train_config.seed, fp16=self.train_config.fp16,
                                 load_best_model_at_end=True, metric_for_best_model='eval_loss')
        trainer = Trainer(model=self.model, args=args, train_dataset=self.train_dataset, eval_dataset=self.eval_dataset, tokenizer=self.tokenizer, data_collator=self.collator)
        start = time.perf_counter(); trainer.train(); end = time.perf_counter()
        outputs = trainer.predict(self.eval_dataset); logits = outputs.predictions; labels = outputs.label_ids.tolist()
        metrics = eval_distilbert_logits(logits, labels)
        trainer.save_model(self.output_dir); self.tokenizer.save_pretrained(self.output_dir)
        return LoraResult(metrics=metrics, train_time_sec=(end-start), output_dir=self.output_dir)


if __name__ == '__main__':
    lft = LoraFineTuner()