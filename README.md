# T5句子改写微调项目

本项目使用T5-small模型进行句子改写任务的微调，包含自定义训练损失函数和推理生成逻辑。

## 项目结构

```
.
├── config.py              # 配置文件（模型、训练、推理参数）
├── data_loader.py         # 数据加载和预处理模块
├── train.py              # 训练脚本（包含自定义损失函数）
├── inference.py          # 推理脚本（包含自定义生成逻辑）
├── requirements.txt      # 项目依赖
└── README.md            # 项目说明文档
```

## 功能特性

### 1. 自定义训练损失函数

在 `train.py` 中的 `CustomT5Model` 类实现了以下自定义损失：

- **标准交叉熵损失**：基础的序列到序列损失
- **语义相似度损失**：通过嵌入空间相似度保持原句语义
- **长度平衡损失**：鼓励生成相似长度的改写句子

### 2. 自定义推理生成逻辑

在 `inference.py` 中的 `CustomParaphraseGenerator` 类实现了：

- **多候选生成**：生成多个候选并进行评分
- **语义相似度评估**：使用嵌入空间计算语义相似度
- **多样性评分**：平衡语义保持和表达多样性
- **自定义beam search**：带语义约束的beam search生成

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 准备数据

数据格式应为包含原始句子和改写句子的字典列表：

```python
data = [
    {
        "original": "今天天气真好",
        "paraphrase": "今天是个好天气"
    },
    {
        "original": "我喜欢吃苹果",
        "paraphrase": "苹果是我喜欢的水果"
    },
    # ... 更多数据
]
```

### 2. 训练模型

修改 `config.py` 中的配置参数，然后运行：

```bash
python train.py
```

或者使用自定义数据：

```python
from train import train
from data_loader import ParaphraseDataLoader
from config import ModelConfig, TrainingConfig
from transformers import T5Tokenizer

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

# 准备你的数据
your_data = [...]  # 你的数据列表

# 创建数据集
train_dataset = data_loader.create_dataset(data=your_data)

# 开始训练
train(model_config, training_config, train_dataset)
```

### 3. 推理生成

训练完成后，使用推理脚本生成改写句子：

```python
from inference import CustomParaphraseGenerator
from config import InferenceConfig

# 配置
inference_config = InferenceConfig()
model_path = "./output/checkpoint-best"  # 你的模型路径

# 创建生成器
generator = CustomParaphraseGenerator(model_path, inference_config)

# 生成改写
sentence = "今天天气真好"
paraphrase = generator.generate_paraphrase(
    sentence,
    use_custom_generation=True  # 使用自定义生成逻辑
)

print(f"原文: {sentence}")
print(f"改写: {paraphrase}")
```

或者批量生成：

```python
sentences = ["句子1", "句子2", "句子3"]
results = generator.batch_generate(sentences, use_custom_generation=True)
```

## 配置说明

### 模型配置 (ModelConfig)

- `model_name`: 模型名称，默认 "t5-small"
- `max_length`: 输入序列最大长度
- `max_target_length`: 目标序列最大长度

### 训练配置 (TrainingConfig)

- `num_train_epochs`: 训练轮数
- `per_device_train_batch_size`: 训练批次大小
- `learning_rate`: 学习率
- `output_dir`: 模型输出目录
- 更多参数见 `config.py`

### 推理配置 (InferenceConfig)

- `model_path`: 模型路径
- `max_length`: 生成最大长度
- `num_beams`: beam search数量
- `temperature`: 采样温度
- `repetition_penalty`: 重复惩罚
- 更多参数见 `config.py`

## 自定义损失函数详解

### 语义相似度损失

通过比较输入和输出的嵌入表示来保持语义一致性：

```python
semantic_loss = F.mse_loss(input_mean_embed, label_mean_embed)
```

### 长度平衡损失

鼓励生成的句子长度与输入句子长度相近：

```python
length_loss = torch.abs(predicted_lengths - label_lengths).mean()
```

### 总损失

```python
total_loss = (
    ce_loss * 1.0 +           # 标准交叉熵损失
    semantic_loss * 0.3 +      # 语义相似度损失
    length_loss * 0.1          # 长度平衡损失
)
```

## 自定义生成逻辑详解

### 多候选生成

生成多个候选句子，每个候选使用不同的temperature：

```python
for i in range(num_candidates):
    temp = base_temperature * (1.0 + i * 0.1)
    candidate = generate_with_temperature(temp)
```

### 评分机制

综合语义相似度和多样性评分：

```python
total_score = similarity_score * 0.7 + diversity_score * 0.3
```

### 语义相似度计算

使用嵌入空间的余弦相似度：

```python
cosine_sim = F.cosine_similarity(input_embed, gen_embed)
similarity = (cosine_sim + 1) / 2  # 归一化到0-1
```

## 注意事项

1. **数据格式**：确保数据格式符合要求（见数据准备部分）
2. **模型路径**：推理时确保模型路径正确
3. **GPU内存**：如果GPU内存不足，可以减小batch size或使用梯度累积
4. **自定义损失权重**：可以根据任务需求调整损失函数中的权重参数

## 扩展建议

1. **数据增强**：可以添加数据增强策略（同义词替换、回译等）
2. **评估指标**：添加BLEU、ROUGE等评估指标
3. **早停策略**：在训练中添加早停机制
4. **模型检查点**：定期保存检查点以便恢复训练

## 许可证

本项目仅供学习和研究使用。

