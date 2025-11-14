from dataclasses import dataclass, field
from typing import List

@dataclass
class ModelConfig:
    model_name: str = "google-t5/t5-small"
    max_length: int = 128
    max_target_length: int = 128
    alpha_weight: float = 0.5
    k: int = 5
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q", "v"])


@dataclass
class TrainingConfig:
    """训练配置"""
    output_dir: str = "./output"
    num_train_epochs: int = 10
    per_device_train_batch_size: int = 64
    per_device_eval_batch_size: int = 64
    learning_rate: float = 5e-5
    warmup_steps: int = 500
    weight_decay: float = 0.01
    logging_dir: str = "./logs"
    logging_steps: int = 100
    save_steps: int = 500
    eval_steps: int = 500
    gradient_accumulation_steps: int = 1
    fp16: bool = False
    seed: int = 42


@dataclass
class InferenceConfig:
    """推理配置"""
    model_path: str = "./output/checkpoint-best"
    max_length: int = 128
    min_length: int = 10
    num_beams: int = 4
    length_penalty: float = 1.0
    repetition_penalty: float = 1.2
    temperature: float = 0.7
    do_sample: bool = True
    top_p: float = 0.9
    top_k: int = 50

