# 高级人工智能课程作业（LoRA解读）

## 安装依赖的python库
```
conda create -n env python=3.12
conda activate env

pip install -r requirements.txt
```


## 从huggingface下载预训练模型

- 下载huggingface-cli客户端工具
- 下载模型
```
hf download FacebookAI/roberta-base
hf download google-t5/t5-small
```

## 实验

在课程作业中，我们做了两实验：

### 实验一

- 微调Roberta-base做情感分类任务(SST-2数据集)，对应代码在main_bert.ipynb

- 实验结果：

| 方法            | ACC  | F1   |
|---------------|------|------|
| lora          | 92.1 | 92.1 |
| prefix-tuning | 73.1 | 73.0 |

![](./fig/img1.png)


***

- 实验二：微调t5-small做句子改写任务(QQP数据集)，对应代码在main_t5.ipynb

- 实验结果：

| 方法            | BLUE | ROUGE-L |
|---------------|------|---------|
| lora          | 66.4 | 85.9    |
| prefix-tuning | 9.5  | 26.3    |

![](./fig/img2.png)



