# CodEOE

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 1.12+](https://img.shields.io/badge/pytorch-1.12%2B-red.svg)](https://pytorch.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](README.md) | [中文](README_zh.md)

## 概览

本仓库包含我们论文的官方代码实现和数据集：**CodEOE: A Benchmark for Jointly Extracting Cross-Document Events and Opinions from Social Media**（跨文档事件与观点联合抽取基准）。

传统的信息抽取方法通常将**事件抽取 (EE)** 和**观点/情感分析 (Opinion/Sentiment Analysis)** 割裂开来，忽略了在跨文档语境中，“发生了什么（事件）”与“人们对此有何感受（观点）”之间深层的语义协同作用。为了弥合这一鸿沟，我们提出了**跨文档事件-观点抽取 (CodEOE)** 挑战任务。 

给定一组来自社交媒体的跨文档长文本，CodEOE 旨在联合抽取：
1. **事件触发词 (Event Triggers)** 及其对应的**论元 (Arguments)**。
2. 针对这些事件的**观点 (Opinions)** 以及它们明确的**情感极性 (Sentiment Polarities)**。

我们引入了一个端到端的多任务网格标记 (grid-tagging) 模型，该模型配备了**交互式注意力模块 (Interactive Attention Module)** 和**旋转位置编码 (Rotary Position Embedding, RoPE)**，以有效应对多文档场景下的规模不平衡、跨文档共指以及细粒度关联等挑战。

---

## 目录

- [概览](#概览)
- [快速开始](#快速开始)
  - [环境配置](#环境配置)
  - [数据集准备](#数据集准备)
  - [预训练语言模型](#预训练语言模型)
- [代码使用](#代码使用)
  - [一键运行：训练与评估](#一键运行训练与评估)
  - [超参数配置](#超参数配置)
- [仓库结构](#仓库结构)
- [主要实验结果](#主要实验结果)
- [引用](#引用)
- [许可证](#许可证)
- [致谢](#致谢)

---

## 快速开始

### 环境配置

请创建虚拟环境并安装所需依赖。本代码库在 Python 3.8+ 和 PyTorch 1.12.1+ (CUDA 11.6) 环境下测试通过。

```bash
# 克隆仓库
git clone [https://github.com/osakana373/CodEOE.git](https://github.com/osakana373/CodEOE.git)
cd CodEOE

# 安装依赖
pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 --extra-index-url [https://download.pytorch.org/whl/cu116](https://download.pytorch.org/whl/cu116)
pip install transformers==4.26.1 attrdict pyyaml scipy tqdm loguru
```

### 数据集准备

我们提供了一个高质量的人工标注双语（中文和英文）CodEOE 数据集，包含超过 6,000 个事件触发词-论元对和 4,000 个触发词-观点-情感三元组。

请将您的数据集文件按照如下结构放置在 `data/` 目录下：

```text
data/
└── dataset/
    ├── jsons_zh/
    │   ├── train.json
    │   ├── valid.json
    │   └── test.json
    └── jsons_en/
        ├── train.json
        ├── valid.json
        └── test.json
```

JSON 文件中的每个实例都遵循交互式对话/多文档结构，包含 `doc_id`、句子序列以及 `event_mentions`（含触发词、论元、观点和情感极性等字段）。

### 预训练语言模型

请从 HuggingFace 下载预训练语言模型，并将其放入 `models/` 文件夹中：

* 英文模型：[roberta-base](https://huggingface.co/roberta-base)
* 中文模型：[chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext)

预期的目录结构如下：

```text
models/
├── roberta-base/
└── chinese-roberta-wwm-ext/
```

---

## 代码使用

### 一键运行：训练与评估

我们在 `scripts/` 目录下提供了 shell 脚本，用于自动运行完整的端到端训练和评估流水线。

* **在中文数据集上训练并评估：**
```bash
bash scripts/train_zh.sh
```


* **在英文数据集上训练并评估：**
```bash
bash scripts/train_en.sh
```



脚本会自动执行数据预处理（Token化与中英文索引重新对齐）、构建网格关系矩阵、将缓存数据保存至 `data/preprocessed/`，使用混合精度（`torch.cuda.amp`）训练模型，并将细粒度的评估指标输出到 `zh_test_score.txt` 或 `en_test_score.txt` 中。

### 超参数配置

您可以通过编辑 `src/config.yaml` 或在运行 `main.py` 时传入命令行参数来调整超参数。命令行参数的优先级高于 `config.yaml` 中的配置。

关键配置项示例：

```yaml
# src/config.yaml
cuda_index: 0
seed: 42
epoch_size: 30
batch_size: 1
lr: 1e-3        # 网格标记等顶层网络的学习率
bert_lr: 1e-5   # 预训练语言模型底层的学习率
weight_decay: 0.01
max_length: 512
```

---

## 仓库结构

```text
.
├── main.py                  # 训练与评估循环的主入口程序
├── src/
│   ├── config.yaml          # 全局超参数与路径配置文件
│   ├── common.py            # 全局设置（随机种子、标签映射）与词元对解码规则
│   ├── model.py             # 模型核心架构（包含 RoPE 的 BertWordPair 与 ConvAttentionLayer）
│   ├── preprocess.py        # 社交媒体特殊字符处理与跨文档中英文 Token 级对齐
│   ├── run_eval.py          # 支持精确匹配与部分匹配 (LCS) 的多任务细粒度评估模块
│   └── utils.py             # 自定义 Dataset、DataLoader 与关系矩阵构建工具
└── scripts/
    ├── train_zh.sh          # 中文数据集端到端运行脚本
    └── train_en.sh          # 英文数据集端到端运行脚本
```

---

## 主要实验结果

相较于极具竞争力的信息抽取流水线和大型语言模型（例如 Llama3-8B-Instruct、Qwen2.5-7B-Instruct 在 Few-shot 设定下的表现），我们的端到端网格标记模型在细粒度的精确匹配 (Exact Match) 和部分匹配 (Partial Match) 指标下均展现出了优异的性能。

在评估过程中，程序会自动计算并记录多项任务（触发词、论元、观点、触发词-论元、触发词-观点、触发词-观点-情感）的详细 F1 分数。有关全面的实验对比表格和详细分析，请参阅我们的论文。

---

## 引用

如果您发现我们的工作、数据集或代码对您的研究有帮助，请考虑引用我们的论文：

```bibtex
@inproceedings{CodEOE,
  author={Wang, Zixuan and Hu, Yun and Yuan, Mengying and He, Kang and Li, Fei and Ma, Huisheng and Ji, Donghong and Teng, Chong},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}, 
  title={CodEOE: A Benchmark for Jointly Extracting Cross-Document Events and Opinions From Social Media}, 
  year={2026},
  pages={18992-18996}
}
```

---

## 许可证

本项目遵循 **Apache-2.0 许可证** 开源 - 有关详细信息，请参阅 [LICENSE](https://www.google.com/search?q=LICENSE) 文件。

---

## 致谢

* 本代码库的部分实现基于现代信息抽取框架中的网格标记 (grid-tagging) 词元交互架构。
* 感谢武汉大学空天信息安全与可信计算教育部重点实验室对本项目的支持。

```
