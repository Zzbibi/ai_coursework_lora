from typing import List, Dict, Optional

from datasets import Dataset, load_dataset
from transformers import T5Tokenizer


class ParaphraseDataLoader:
    
    def __init__(self, tokenizer: T5Tokenizer, max_length: int, max_target_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_target_length = max_target_length

    
    def preprocess_function(self, examples: Dict) -> Dict:

        original_sentences = examples.get("original", examples.get("sentence", examples.get("input", [])))
        paraphrase_sentences = examples.get("paraphrase", examples.get("rewritten", examples.get("target", [])))
        
        # 添加指令
        inputs = ["paraphrase: {sentence}" for sentence in original_sentences]

        model_inputs = self.tokenizer(
            inputs,
            max_length=self.max_length,
            padding="max_length",
            truncation=True
        )
        
        # Tokenize目标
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

        if data is not None:
            # 使用自定义数据
            dataset = Dataset.from_list(data)
        elif dataset_name is not None:
            # 从HuggingFace加载数据
            dataset = load_dataset(dataset_name, split=split)
        else:
            raise ValueError("必须提供 data 或 dataset_name 之一")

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
                "original": "Katz was born in Sweden in 1947 and moved to New York City at the age of 1.",
                "paraphrase": "Katz was born in 1947 in Sweden and moved to New York at the age of one."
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

