"""
使用示例：演示如何训练和推理
"""
from transformers import T5Tokenizer
from config import ModelConfig, TrainingConfig, InferenceConfig
from data_loader import ParaphraseDataLoader
from train import train
from inference import CustomParaphraseGenerator


def example_training():
    """训练示例"""
    print("=" * 60)
    print("训练示例")
    print("=" * 60)
    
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
    
    # 准备训练数据（这里使用示例数据，实际使用时替换为你的数据）
    training_data = [
        {"original": "今天天气真好", "paraphrase": "今天是个好天气"},
        {"original": "我喜欢吃苹果", "paraphrase": "苹果是我喜欢的水果"},
        {"original": "他正在学习编程", "paraphrase": "他在学习如何编程"},
        {"original": "这部电影很好看", "paraphrase": "这是一部很棒的影片"},
        {"original": "她正在读一本书", "paraphrase": "她在阅读一本书籍"},
    ]
    
    # 扩展数据用于演示（实际训练时使用更多数据）
    train_data = training_data * 20
    
    # 创建训练数据集
    train_dataset = data_loader.create_dataset(data=train_data)
    
    print(f"训练样本数: {len(train_dataset)}")
    print("开始训练...")
    
    # 开始训练
    train(model_config, training_config, train_dataset)
    
    print("训练完成！")


def example_inference():
    """推理示例"""
    print("\n" + "=" * 60)
    print("推理示例")
    print("=" * 60)
    
    # 配置
    inference_config = InferenceConfig()
    model_path = inference_config.model_path
    
    # 注意：确保模型已经训练完成
    try:
        # 创建生成器
        generator = CustomParaphraseGenerator(model_path, inference_config)
        
        # 测试句子
        test_sentences = [
            "今天天气真好",
            "我喜欢吃苹果",
            "他正在学习编程",
            "这部电影很好看",
        ]
        
        print("\n使用自定义生成逻辑：")
        print("-" * 60)
        for sentence in test_sentences:
            paraphrase = generator.generate_paraphrase(
                sentence,
                use_custom_generation=True
            )
            print(f"原文: {sentence}")
            print(f"改写: {paraphrase}")
            print()
        
        print("\n使用标准生成逻辑：")
        print("-" * 60)
        for sentence in test_sentences:
            paraphrase = generator.generate_paraphrase(
                sentence,
                use_custom_generation=False
            )
            print(f"原文: {sentence}")
            print(f"改写: {paraphrase}")
            print()
        
        # 批量生成
        print("\n批量生成：")
        print("-" * 60)
        results = generator.batch_generate(test_sentences, use_custom_generation=True)
        for original, rewritten in zip(test_sentences, results):
            print(f"原文: {original}")
            print(f"改写: {rewritten}")
            print()
            
    except Exception as e:
        print(f"推理失败: {e}")
        print("请确保模型已经训练完成，并检查模型路径是否正确。")


def example_with_custom_data():
    """使用自定义数据的示例"""
    print("\n" + "=" * 60)
    print("使用自定义数据示例")
    print("=" * 60)
    
    # 你的自定义数据
    custom_data = [
        {"original": "句子1", "paraphrase": "改写后的句子1"},
        {"original": "句子2", "paraphrase": "改写后的句子2"},
        # 添加更多数据...
    ]
    
    model_config = ModelConfig()
    training_config = TrainingConfig()
    tokenizer = T5Tokenizer.from_pretrained(model_config.model_name)
    
    data_loader = ParaphraseDataLoader(
        tokenizer=tokenizer,
        max_length=model_config.max_length,
        max_target_length=model_config.max_target_length
    )
    
    # 创建数据集
    dataset = data_loader.create_dataset(data=custom_data)
    
    print(f"数据集大小: {len(dataset)}")
    print("可以使用此数据集进行训练")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "train":
            example_training()
        elif sys.argv[1] == "inference":
            example_inference()
        elif sys.argv[1] == "custom":
            example_with_custom_data()
        else:
            print("用法:")
            print("  python example_usage.py train      # 运行训练示例")
            print("  python example_usage.py inference  # 运行推理示例")
            print("  python example_usage.py custom     # 查看自定义数据示例")
    else:
        print("请选择要运行的示例:")
        print("  1. 训练示例: python example_usage.py train")
        print("  2. 推理示例: python example_usage.py inference")
        print("  3. 自定义数据示例: python example_usage.py custom")

