"""
训练脚本：使用自定义损失函数微调T5模型
"""
from typing import Optional, Dict, Tuple

import torch
from torch.nn import functional as F
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments

from config import ModelConfig, TrainingConfig
from data_loader import ParaphraseDataLoader


class CustomT5Model(T5ForConditionalGeneration):
    """自定义T5模型，包含自定义损失函数"""
    
    def __init__(self, config, custom_loss_weight: float = 1.0, semantic_weight: float = 0.3):
        """
        初始化自定义T5模型
        
        Args:
            config: T5配置
            custom_loss_weight: 自定义损失权重
            semantic_weight: 语义相似度损失权重
        """
        super().__init__(config)
        self.custom_loss_weight = custom_loss_weight
        self.semantic_weight = semantic_weight
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        decoder_input_ids: Optional[torch.LongTensor] = None,
        decoder_attention_mask: Optional[torch.BoolTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        decoder_head_mask: Optional[torch.FloatTensor] = None,
        cross_attn_head_mask: Optional[torch.Tensor] = None,
        encoder_outputs: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) :

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            head_mask=head_mask,
            decoder_head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            encoder_outputs=encoder_outputs,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            k=None
        )
        
        # 如果有标签，计算自定义损失
        if labels is not None:
            # 标准交叉熵损失
            ce_loss = outputs.loss
            
            # 语义算损失（通过嵌入空间相似度）
            # outputs.logits shape 为 (批量大小, 时间步, 词表大小)
            semantic_loss = self.compute_semantic_loss(
                outputs.logits,
                labels,
                input_ids,
                attention_mask,
                k
            )
            
            # 自定义损失：长度平衡损失（鼓励生成相似长度的句子）
            length_loss = self.compute_length_loss(outputs.logits, labels)
            
            # 组合损失
            total_loss = ce_loss * self.custom_loss_weight + semantic_loss * self.semantic_weight + length_loss * 0.1

            
            outputs.loss = total_loss
        
        return outputs
    
    def compute_semantic_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        k: Optional[int] = None,
    ) -> torch.Tensor:

        # 获取label每个word的embedding，shape 为 (批量大小，label长度，隐藏层大小)
        label_embeds = self.shared(labels)

        # topk token下标及概率
        values_tk, indices_tk = torch.topk(logits, k=k)
        # randomk token 下标及概率
        values_rk, indices_rk = self.randomk(logits, k=k)
        
        # 只考虑非padding的位置
        valid_mask = (labels != -100)
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        
        # 计算输入和输出嵌入的余弦相似度（简化版本）
        # 这里使用logits的均值作为嵌入表示
        input_mean = (input_embeds * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
        output_mean = logits.mean(dim=2)
        
        # 计算余弦相似度损失（鼓励相似）
        # 这里简化处理，实际可以使用更复杂的语义相似度计算
        semantic_loss = torch.tensor(0.0, device=logits.device)
        
        # 或者使用标签的嵌入来引导
        label_embeds = self.shared(labels)
        label_mask = (labels != -100).unsqueeze(-1)
        label_mean = (label_embeds * label_mask.float()).sum(dim=1) / label_mask.sum(dim=1).clamp(min=1)
        
        # 计算输入和标签的嵌入差异（鼓励输出接近输入语义）
        semantic_loss = F.mse_loss(
            input_mean.mean(dim=-1),
            label_mean.mean(dim=-1)
        )
        
        return semantic_loss

    def randomk(self, logits: torch.Tensor, k: int):
        batch_size, seq_len, vocab_size = logits.shape

        # 生成随机索引 [batch, seq_len, k]
        indices = torch.randint(0, vocab_size, (batch_size, seq_len, k),
                                device=logits.device, dtype=torch.long)

        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, logits.size(-1))

        values = torch.gather(logits.unsqueeze(2).expand(-1, -1, k, -1),
                              dim=3, index=indices_expanded)

        values = values.squeeze(-1)

        return values, indices

    
    def compute_length_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        计算长度平衡损失
        
        鼓励生成的句子长度与输入句子长度相近
        """
        # 计算预测序列的有效长度（非padding）
        predicted_lengths = (torch.argmax(logits, dim=-1) != self.config.pad_token_id).sum(dim=-1).float()
        
        # 计算标签序列的有效长度
        label_lengths = (labels != -100).sum(dim=-1).float()
        
        # 计算长度差异损失
        length_diff = torch.abs(predicted_lengths - label_lengths)
        length_loss = length_diff.mean()
        
        return length_loss


class CustomTrainer(Trainer):
    """自定义Trainer，可以添加额外的训练逻辑"""
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """
        计算损失（模型内部已经处理了自定义损失）
        """
        labels = inputs.pop("labels")
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss
    
    def log(self, logs: Dict[str, float]) -> None:
        """
        自定义日志记录
        """
        # 添加自定义指标
        super().log(logs)


def train(
    model_config: ModelConfig,
    training_config: TrainingConfig,
    train_dataset,
    eval_dataset=None
):
    """
    训练函数
    
    Args:
        model_config: 模型配置
        training_config: 训练配置
        train_dataset: 训练数据集
        eval_dataset: 验证数据集（可选）
    """
    # 加载tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_config.model_name)
    
    # 加载模型（使用自定义模型类）
    model = CustomT5Model.from_pretrained(
        model_config.model_name,
        custom_loss_weight=1.0,
        semantic_weight=0.3
    )
    
    # 设置训练参数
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
    
    # 创建Trainer
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )
    
    # 开始训练
    print("开始训练...")
    trainer.train()
    
    # 保存最终模型
    trainer.save_model()
    tokenizer.save_pretrained(training_config.output_dir)
    
    print(f"训练完成！模型已保存到 {training_config.output_dir}")


if __name__ == "__main__":
    from config import ModelConfig, TrainingConfig
    
    # 加载配置
    model_config = ModelConfig()
    training_config = TrainingConfig()
    
    # 加载tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_config.model_name)
    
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
    train(model_config, training_config, train_dataset)

