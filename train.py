from typing import Optional

from datasets import Dataset
from torch.nn import Module
from transformers import T5Tokenizer, Trainer, TrainingArguments
from peft import LoraConfig, TaskType, get_peft_model

from config import TrainingConfig, ModelConfig
from data_loader import ParaphraseDataLoader
from model import Model


def train(
    model: Optional[Module] = None,
    tokenizer: Optional[T5Tokenizer] = None,
    training_config: Optional[TrainingConfig] = None,
    train_dataset:  Optional[Dataset] = None,
    eval_dataset: Optional[Dataset] = None
):

    training_args = TrainingArguments(
        output_dir=training_config.output_dir,
        num_train_epochs=training_config.num_train_epochs,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        learning_rate=training_config.learning_rate,
        warmup_steps=training_config.warmup_steps,
        weight_decay=training_config.weight_decay,
        logging_dir=training_config.logging_dir,
        logging_steps=training_config.logging_steps,
        save_steps=training_config.save_steps,
        eval_steps=training_config.eval_steps if eval_dataset else None,
        save_strategy="steps",
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="loss",
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        fp16=training_config.fp16,
        seed=training_config.seed,
        report_to="tensorboard" if training_config.logging_dir else None,
        use_cpu=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    print("开始训练...")
    trainer.train(resume_from_checkpoint=False)
    
    # 保存最终模型
    trainer.save_model()
    tokenizer.save_pretrained(training_config.output_dir)
    
    print(f"训练完成！模型已保存到 {training_config.output_dir}")


if __name__ == "__main__":

    # 加载配置
    model_config = ModelConfig()
    training_config = TrainingConfig()
    
    # 加载tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_config.model_name)

    # 加载模型
    model = Model.from_pretrained(
        model_config.model_name,
        alpha_weight=model_config.alpha_weight,
        k=model_config.k,
    )

    if model_config.use_lora:
        lora_config = LoraConfig(
            r=model_config.lora_r,
            lora_alpha=model_config.lora_alpha,
            lora_dropout=model_config.lora_dropout,
            target_modules=model_config.lora_target_modules,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    
    # 创建数据加载器
    data_loader = ParaphraseDataLoader(
        tokenizer=tokenizer,
        max_length=model_config.max_length,
        max_target_length=model_config.max_target_length
    )

    train_data = ParaphraseDataLoader.load_data()
    
    # 创建训练数据集
    train_dataset = data_loader.create_dataset(data=train_data)
    
    # 开始训练
    train(model, tokenizer, training_config, train_dataset)

