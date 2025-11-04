"""
数据处理模块：加载和预处理数据
"""
from datasets import Dataset, load_dataset
from transformers import T5Tokenizer
from typing import List, Dict, Optional
import torch


class ParaphraseDataLoader:
    """句子改写数据加载器"""
    
    def __init__(self, tokenizer: T5Tokenizer, max_length: int = 512, max_target_length: int = 128):
        """
        初始化数据加载器
        
        Args:
            tokenizer: T5 tokenizer
            max_length: 输入序列最大长度
            max_target_length: 目标序列最大长度
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_target_length = max_target_length
    
    def preprocess_function(self, examples: Dict) -> Dict:
        """
        预处理函数：将原始数据转换为模型输入格式
        
        Args:
            examples: 包含原始句子对的数据字典
            
        Returns:
            处理后的数据字典
        """
        # 假设输入格式为 {"original": [...], "paraphrase": [...]}
        # 或者 {"sentence": [...], "rewritten": [...]}
        original_sentences = examples.get("original", examples.get("sentence", examples.get("input", [])))
        paraphrase_sentences = examples.get("paraphrase", examples.get("rewritten", examples.get("target", [])))
        
        # T5的输入格式：在句子前加上"paraphrase: "前缀
        inputs = [f"paraphrase: {sentence}" for sentence in original_sentences]
        
        # Tokenize输入（返回Python列表，而不是tensors）
        model_inputs = self.tokenizer(
            inputs,
            max_length=self.max_length,
            padding="max_length",
            truncation=True
        )
        
        # Tokenize目标
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                paraphrase_sentences,
                max_length=self.max_target_length,
                padding="max_length",
                truncation=True
            )
        
        # 将padding token的标签设为-100（在计算损失时会被忽略）
        labels_input_ids = labels["input_ids"]
        labels_input_ids = [
            [-100 if token_id == self.tokenizer.pad_token_id else token_id 
             for token_id in label_ids]
            for label_ids in labels_input_ids
        ]
        
        model_inputs["labels"] = labels_input_ids
        
        return model_inputs
    
    def create_dataset(self, data: Optional[List[Dict]] = None, 
                      dataset_name: Optional[str] = None,
                      split: str = "train") -> Dataset:
        """
        创建数据集
        
        Args:
            data: 自定义数据列表，格式为 [{"original": "...", "paraphrase": "..."}, ...]
            dataset_name: HuggingFace数据集名称（如果使用）
            split: 数据集分割
            
        Returns:
            处理后的Dataset对象
        """
        if data is not None:
            # 使用自定义数据
            dataset = Dataset.from_list(data)
        elif dataset_name is not None:
            # 从HuggingFace加载数据
            dataset = load_dataset(dataset_name, split=split)
        else:
            raise ValueError("必须提供 data 或 dataset_name 之一")
        
        # 应用预处理
        dataset = dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        
        return dataset
    
    @staticmethod
    def create_sample_data() -> List[Dict]:
        """
        创建示例数据用于测试
        
        Returns:
            示例数据列表
        """
        return [
            {
                "original": "今天天气真好",
                "paraphrase": "今天是个好天气"
            },
            {
                "original": "我喜欢吃苹果",
                "paraphrase": "苹果是我喜欢的水果"
            },
            {
                "original": "他正在学习编程",
                "paraphrase": "他在学习如何编程"
            },
        ]

