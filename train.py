from typing import Optional

from datasets import Dataset
from transformers import T5Tokenizer, Trainer, TrainingArguments

from config import TrainingConfig, ModelConfig
from data_loader import ParaphraseDataLoader
from model import Model


def train(
    model: Optional[Model] = None,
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
        evaluation_strategy="steps" if eval_dataset else "no",
        save_strategy="steps",
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="loss",
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        fp16=training_config.fp16,
        seed=training_config.seed,
        report_to="tensorboard" if training_config.logging_dir else None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    print("开始训练...")
    trainer.train()
    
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
    model = Model.from_pretrained(model_config.model_name, alpha_weight=model_config.alpha_weight)
    
    # 创建数据加载器
    data_loader = ParaphraseDataLoader(
        tokenizer=tokenizer,
        max_length=model_config.max_length,
        max_target_length=model_config.max_target_length
    )
    
    # 创建示例数据集（实际使用时替换为真实数据）
    sample_data = ParaphraseDataLoader.create_sample_data()
    train_data = sample_data * 100  # 扩展数据用于演示
    
    # 创建训练数据集
    train_dataset = data_loader.create_dataset(data=train_data)
    
    # 开始训练
    train(model, tokenizer, training_config, train_dataset)

