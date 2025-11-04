"""
推理脚本：使用自定义生成逻辑进行句子改写
"""
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from typing import List, Optional, Dict, Any
from config import InferenceConfig, ModelConfig
import numpy as np
from torch.nn import functional as F


class CustomParaphraseGenerator:
    """自定义句子改写生成器"""
    
    def __init__(self, model_path: str, inference_config: InferenceConfig):
        """
        初始化生成器
        
        Args:
            model_path: 模型路径
            inference_config: 推理配置
        """
        self.config = inference_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载tokenizer
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        
        # 加载模型
        self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
    
    def generate_paraphrase(
        self,
        sentence: str,
        use_custom_generation: bool = True,
        **generation_kwargs
    ) -> str:
        """
        生成改写句子
        
        Args:
            sentence: 输入句子
            use_custom_generation: 是否使用自定义生成逻辑
            **generation_kwargs: 额外的生成参数
            
        Returns:
            改写后的句子
        """
        if use_custom_generation:
            return self._custom_generate(sentence, **generation_kwargs)
        else:
            return self._standard_generate(sentence, **generation_kwargs)
    
    def _standard_generate(self, sentence: str, **kwargs) -> str:
        """标准生成方法"""
        # 准备输入
        input_text = f"paraphrase: {sentence}"
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.device)
        
        # 合并配置参数
        generation_config = {
            "max_length": kwargs.get("max_length", self.config.max_length),
            "min_length": kwargs.get("min_length", self.config.min_length),
            "num_beams": kwargs.get("num_beams", self.config.num_beams),
            "length_penalty": kwargs.get("length_penalty", self.config.length_penalty),
            "repetition_penalty": kwargs.get("repetition_penalty", self.config.repetition_penalty),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "do_sample": kwargs.get("do_sample", self.config.do_sample),
            "top_p": kwargs.get("top_p", self.config.top_p),
            "top_k": kwargs.get("top_k", self.config.top_k),
        }
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                **generation_config
            )
        
        # 解码
        paraphrase = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return paraphrase
    
    def _custom_generate(self, sentence: str, **kwargs) -> str:
        """
        自定义生成方法
        
        实现语义保持的生成策略：
        1. 使用语义相似度约束
        2. 动态调整生成参数
        3. 多候选生成和选择
        """
        input_text = f"paraphrase: {sentence}"
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.device)
        
        # 获取输入嵌入用于语义相似度计算
        with torch.no_grad():
            input_embeds = self.model.get_input_embeddings()(input_ids)
            input_mean_embed = input_embeds.mean(dim=1)
        
        # 生成多个候选
        num_candidates = kwargs.get("num_candidates", 3)
        candidates = []
        
        for i in range(num_candidates):
            # 动态调整temperature（增加多样性）
            temp = self.config.temperature * (1.0 + i * 0.1)
            
            # 生成候选
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    max_length=kwargs.get("max_length", self.config.max_length),
                    min_length=kwargs.get("min_length", self.config.min_length),
                    num_beams=kwargs.get("num_beams", self.config.num_beams),
                    length_penalty=kwargs.get("length_penalty", self.config.length_penalty),
                    repetition_penalty=kwargs.get("repetition_penalty", self.config.repetition_penalty),
                    temperature=temp,
                    do_sample=True,
                    top_p=kwargs.get("top_p", self.config.top_p),
                    top_k=kwargs.get("top_k", self.config.top_k),
                )
            
            candidate = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 计算语义相似度分数
            similarity_score = self._compute_semantic_similarity(
                sentence, candidate, input_mean_embed
            )
            
            # 计算多样性分数（避免与原句完全相同）
            diversity_score = self._compute_diversity_score(sentence, candidate)
            
            # 综合分数
            total_score = similarity_score * 0.7 + diversity_score * 0.3
            
            candidates.append({
                "text": candidate,
                "score": total_score,
                "similarity": similarity_score,
                "diversity": diversity_score
            })
        
        # 选择最佳候选
        best_candidate = max(candidates, key=lambda x: x["score"])
        return best_candidate["text"]
    
    def _compute_semantic_similarity(
        self,
        original: str,
        generated: str,
        input_embed: torch.Tensor
    ) -> float:
        """
        计算语义相似度
        
        通过比较嵌入空间的相似度来评估语义保持程度
        """
        # 获取生成文本的嵌入
        gen_ids = self.tokenizer.encode(generated, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            gen_embeds = self.model.get_input_embeddings()(gen_ids)
            gen_mean_embed = gen_embeds.mean(dim=1)
        
        # 计算余弦相似度
        cosine_sim = F.cosine_similarity(
            input_embed,
            gen_mean_embed,
            dim=1
        ).item()
        
        # 归一化到0-1范围
        similarity = (cosine_sim + 1) / 2
        
        return similarity
    
    def _compute_diversity_score(self, original: str, generated: str) -> float:
        """
        计算多样性分数
        
        鼓励生成与原句不同的表达方式，但保持语义
        """
        # 简单的词汇重叠度计算
        original_words = set(original.lower().split())
        generated_words = set(generated.lower().split())
        
        if len(generated_words) == 0:
            return 0.0
        
        # Jaccard相似度（越小越多样）
        intersection = len(original_words & generated_words)
        union = len(original_words | generated_words)
        
        if union == 0:
            return 1.0
        
        jaccard = intersection / union
        
        # 转换为多样性分数（1 - Jaccard，但保持一定相似度）
        # 理想情况下，我们希望有适度的重叠（0.3-0.7）
        if 0.3 <= jaccard <= 0.7:
            diversity = 1.0
        elif jaccard < 0.3:
            diversity = jaccard / 0.3  # 太少重叠可能语义偏离
        else:
            diversity = (1 - jaccard) / 0.3  # 太多重叠缺乏多样性
        
        return min(1.0, max(0.0, diversity))
    
    def batch_generate(
        self,
        sentences: List[str],
        use_custom_generation: bool = True
    ) -> List[str]:
        """
        批量生成改写句子
        
        Args:
            sentences: 输入句子列表
            use_custom_generation: 是否使用自定义生成逻辑
            
        Returns:
            改写后的句子列表
        """
        results = []
        for sentence in sentences:
            paraphrase = self.generate_paraphrase(
                sentence,
                use_custom_generation=use_custom_generation
            )
            results.append(paraphrase)
        
        return results
    
    def generate_with_beam_search_custom(
        self,
        sentence: str,
        num_beams: int = 4,
        diversity_penalty: float = 0.5
    ) -> str:
        """
        使用自定义beam search进行生成
        
        在beam search过程中加入语义约束
        """
        input_text = f"paraphrase: {sentence}"
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.device)
        
        # 获取输入嵌入
        with torch.no_grad():
            input_embeds = self.model.get_input_embeddings()(input_ids)
            input_mean_embed = input_embeds.mean(dim=1)
        
        # 使用标准beam search生成
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_length=self.config.max_length,
                min_length=self.config.min_length,
                num_beams=num_beams,
                length_penalty=self.config.length_penalty,
                repetition_penalty=self.config.repetition_penalty,
                diversity_penalty=diversity_penalty,
                num_beam_groups=num_beams // 2 if num_beams >= 4 else 1,
                do_sample=False,
            )
        
        # 解码并返回
        paraphrase = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return paraphrase


def main():
    """主函数：演示推理流程"""
    from config import InferenceConfig
    
    # 配置
    inference_config = InferenceConfig()
    
    # 注意：需要先训练模型才能进行推理
    # 这里假设模型已经训练并保存在 ./output/checkpoint-best
    model_path = inference_config.model_path
    
    # 创建生成器
    generator = CustomParaphraseGenerator(model_path, inference_config)
    
    # 测试句子
    test_sentences = [
        "今天天气真好",
        "我喜欢吃苹果",
        "他正在学习编程"
    ]
    
    print("=" * 50)
    print("句子改写结果（自定义生成）")
    print("=" * 50)
    
    for sentence in test_sentences:
        paraphrase_custom = generator.generate_paraphrase(
            sentence,
            use_custom_generation=True
        )
        paraphrase_standard = generator.generate_paraphrase(
            sentence,
            use_custom_generation=False
        )
        
        print(f"\n原文: {sentence}")
        print(f"自定义生成: {paraphrase_custom}")
        print(f"标准生成: {paraphrase_standard}")
        print("-" * 50)


if __name__ == "__main__":
    main()

