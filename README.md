
# CodEOE

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 1.12+](https://img.shields.io/badge/pytorch-1.12%2B-red.svg)](https://pytorch.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](README.md) | [中文](README_zh.md)

## Overview

This repository contains the official implementation and dataset for our paper: **CodEOE: A Benchmark for Jointly Extracting Cross-Document Events and Opinions from Social Media**.

Traditional information extraction methods separate **Event Extraction (EE)** and **Opinion/Sentiment Analysis**, overlooking the deep semantic synergy between what happened (events) and how people feel about it (opinions) across multiple documents. To bridge this gap, we propose the **Cross-Document Event-Opinion Extraction (CodEOE)** task. 

Given a collection of cross-document long contexts from social media, CodEOE aims to jointly extract:
1. **Event Triggers** and their corresponding **Arguments**.
2. **Opinions** targeting these events along with their explicit **Sentiment Polarities**.

We introduce an end-to-end multi-task grid-tagging model equipped with an **Interactive Attention Module** and **Rotary Position Embedding (RoPE)** to tackle the scale imbalance, cross-document coreference, and fine-grained correlation challenges.

![Poster](data/poster.png)

---

## Table of Contents

- [Overview](#overview)
- [Getting Started](#getting-started)
  - [Environment Setup](#environment-setup)
  - [Dataset Preparation](#dataset-preparation)
  - [Pre-trained Language Models](#pre-trained-language-models)
- [Code Usage](#code-usage)
  - [Quick Start: Training and Evaluation](#quick-start-training-and-evaluation)
  - [Hyperparameter Configurations](#hyperparameter-configurations)
- [Repository Structure](#repository-structure)
- [Main Results](#main-results)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Getting Started

### Environment Setup

Create a virtual environment and install the required packages. The codebase is tested on Python 3.8+ and PyTorch 1.12.1+ with CUDA 11.6.


```

```text
README.md successfully generated.

```bash
# Clone the repository
git clone [https://github.com/osakana373/CodEOE.git](https://github.com/osakana373/CodEOE.git)
cd CodEOE

# Install dependencies
pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 --extra-index-url [https://download.pytorch.org/whl/cu116](https://download.pytorch.org/whl/cu116)
pip install transformers==4.26.1 attrdict pyyaml scipy tqdm loguru

```

### Dataset Preparation

We provide a high-quality manual bilingual (Chinese and English) CodEOE dataset with 6,000+ event trigger-argument pairs and 4,000+ trigger-opinion-sentiment triplets.

Please arrange your dataset files under the `data/` directory as follows:

```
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

Each instance in the JSON file follows an interactive dialogue/document structure containing `doc_id`, sentences, and `event_mentions` (with triggers, arguments, opinions, and sentiments).

### Pre-trained Language Models

Download the pre-trained language models from HuggingFace and place them into the `models/` folder:

* For English: [roberta-base](https://huggingface.co/roberta-base)
* For Chinese: [chinese-roberta-wwm-ext](https://huggingface.co/hfl/chinese-roberta-wwm-ext)

Expected directory setup:

```
models/
├── roberta-base/
└── chinese-roberta-wwm-ext/

```

---

## Code Usage

### Quick Start: Training and Evaluation

We provide shell scripts in the `scripts/` directory to run the full training and evaluation pipeline automatically.

* **Train and Evaluate on the Chinese Dataset:**
```bash
bash scripts/train_zh.sh

```


* **Train and Evaluate on the English Dataset:**
```bash
bash scripts/train_en.sh

```



The script will automatically perform data preprocessing (tokenization and index realignment), build grid relation matrices, save cache to `data/preprocessed/`, train the model with mixed precision (`torch.cuda.amp`), and output fine-grained evaluation metrics to `zh_test_score.txt` or `en_test_score.txt`.

### Hyperparameter Configurations

You can adjust hyperparameters either by editing `src/config.yaml` or by passing command-line arguments to `main.py`. Command-line arguments will override configuration entries in `config.yaml`.

Key configurations include:

```yaml
# src/config.yaml
cuda_index: 0
seed: 42
epoch_size: 30
batch_size: 1
lr: 1e-3        # Learning rate for grid tagging layers
bert_lr: 1e-5   # Learning rate for pre-trained language model layers
weight_decay: 0.01
max_length: 512

```

---

## Repository Structure

```
.
├── main.py                  # Main entry point for training and evaluation loop
├── src/
│   ├── config.yaml          # Global hyperparameters and path configurations
│   ├── common.py            # Global setups (seed, token-mapping) and word-pair decoding rules
│   ├── model.py             # Model architecture (BertWordPair & ConvAttentionLayer with RoPE)
│   ├── preprocess.py        # Social media text cleaner, UNK character handler, and token aligner
│   ├── run_eval.py          # Multitask evaluation suite supporting Exact Match and Partial Match (LCS)
│   └── utils.py             # Custom Dataset, DataLoader, and relation metrics accumulator
└── scripts/
    ├── train_zh.sh          # Shell script for Chinese dataset pipeline
    └── train_en.sh          # Shell script for English dataset pipeline

```

---

## Main Results

Our end-to-end grid-tagging model delivers exceptional performance under fine-grained exact and partial matching metrics compared to competitive information extraction pipelines and LLMs (e.g., Llama3-8B-Instruct, Qwen2.5-7B-Instruct under few-shot prompts).

Detailed F1 scores across multiple tasks (Triggers, Arguments, Opinions, Tri-Arg, Tri-Opi, Tri-Opi-Senti) are automatically logged during evaluation. Refer to our paper for comprehensive empirical tables and analysis.

---

## Citation

If you find our work, dataset, or code useful for your research, please consider citing our paper:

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

## License

This project is licensed under the **Apache-2.0 License** - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.

---

## Acknowledgements

* Part of the codebase is built upon grid-tagging token-interaction architectures in modern information extraction frameworks.
* Thanks to the National Key Laboratory of Aerospace Information Security and Trusted Computing at Wuhan University for supporting this project.
