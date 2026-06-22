# 🔬 LLM-FineTune-Platform — 大模型微调与推理平台

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-4.45+-ffcc00.svg)](https://huggingface.co/transformers)
[![vLLM](https://img.shields.io/badge/vLLM-0.6+-green.svg)](https://github.com/vllm-project/vllm)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA/QLoRA-orange.svg)](https://github.com/huggingface/peft)
[![Docker](https://img.shields.io/badge/Docker-✓-2496ed.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **对标岗位：BOSS直聘 大模型算法工程师 / AI模型工程师**
>
> 覆盖技能标签：`PyTorch` `LoRA/QLoRA` `SFT` `RLHF/DPO` `vLLM` `DeepSpeed` `分布式训练` `模型部署` `MLOps`

## 📋 项目简介

LLM-FineTune-Platform 是一个完整的大模型微调与推理部署平台，覆盖从数据准备、模型微调（SFT/LoRA/QLoRA/DPO）、评估测试到高性能推理部署的全链路。项目采用模块化设计，支持多种基座模型和微调策略，内置 MLOps 最佳实践。

## 🏗️ 系统架构

```
┌──────────────────────────────────────────────────────────────┐
│                     CLI / Python API                          │
│   $ python -m src.train --config configs/llama3_lora.yaml     │
│   $ python -m src.evaluate --model_path ./output/adapter      │
│   $ python -m src.inference --model_path ./merged_model       │
└──────────────────────────┬───────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────┐
│                      Pipeline Orchestrator                    │
│                                                               │
│  ┌───────────┐  ┌────────────┐  ┌──────────┐  ┌──────────┐ │
│  │   数据     │  │   训练      │  │  评估     │  │  推理     │ │
│  │  管道     │→│   引擎      │→│  引擎     │→│  服务     │ │
│  └───────────┘  └────────────┘  └──────────┘  └──────────┘ │
│       │              │                │              │       │
│  ┌────▼────┐    ┌───▼─────┐    ┌────▼─────┐  ┌───▼──────┐ │
│  │ Hugging  │    │ PyTorch  │    │ 自动化    │  │  vLLM    │ │
│  │ Face     │    │ + PEFT   │    │ 评估      │  │  Server  │ │
│  │ Datasets │    │ + DS     │    │ 报告      │  │          │ │
│  └─────────┘    └──────────┘    └──────────┘  └──────────┘ │
└──────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────┐
│           基础设施 (MLflow / Wandb / Docker / K8s)             │
└──────────────────────────────────────────────────────────────┘
```

## ✨ 核心功能

| 功能模块 | 描述 | 涉及技术 |
|----------|------|----------|
| **SFT 监督微调** | 全参数/部分参数微调，支持多轮对话格式 | PyTorch, Transformers, DeepSpeed |
| **LoRA/QLoRA 高效微调** | 低秩适配，4-bit量化，单卡即可微调7B模型 | PEFT, bitsandbytes |
| **DPO 偏好对齐** | Direct Preference Optimization，人类偏好对齐 | DPO Trainer, TRL |
| **数据集管理** | 数据加载、预处理、质量检查、格式转换 | HuggingFace Datasets |
| **模型评估** | 多维度自动评估（困惑度、BLEU、ROUGE、自定义） | lm-eval-harness |
| **vLLM 推理部署** | 高性能推理服务，支持连续批处理 | vLLM, OpenAI兼容API |
| **实验追踪** | 训练指标、超参数、模型产出全记录 | MLflow / Wandb |
| **模型合并导出** | LoRA权重合并、量化导出、GGUF转换 | PEFT, llama.cpp |

## 🚀 快速开始

### 环境要求

- Python 3.10+
- CUDA 12.1+（GPU训练）
- 至少 16GB GPU 显存（LoRA微调7B模型）或 4×A100（全参数微调）

### 安装

```bash
git clone https://github.com/YOUR_USERNAME/llm-finetune-platform.git
cd llm-finetune-platform

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# (可选) 安装 Flash Attention 加速
pip install flash-attn --no-build-isolation
```

### 快速体验：LoRA 微调 Llama-3

```bash
# 1. 准备数据
python -m src.data.prepare \
  --dataset_name "timdettmers/openassistant-guanaco" \
  --output_dir ./data/processed \
  --max_samples 1000

# 2. LoRA 微调
python -m src.train.run \
  --config configs/llama3_8b_lora.yaml \
  --data_path ./data/processed \
  --output_dir ./output/llama3-lora

# 3. 评估模型
python -m src.evaluate.eval \
  --model_path ./output/llama3-lora \
  --benchmark "mmlu,hellaswag" \
  --output_dir ./output/eval_results

# 4. 合并并部署推理
python -m src.inference.merge_export \
  --base_model meta-llama/Meta-Llama-3-8B \
  --adapter_path ./output/llama3-lora \
  --output_path ./output/merged

python -m src.inference.serve \
  --model_path ./output/merged \
  --port 8080
```

## 📁 项目结构

```
llm-finetune-platform/
├── src/
│   ├── data/                 # 数据处理
│   │   ├── prepare.py        # 数据准备入口
│   │   ├── dataset.py        # 自定义数据集类
│   │   ├── preprocessor.py   # 数据预处理
│   │   └── quality_check.py  # 数据质量检查
│   ├── train/                # 训练引擎
│   │   ├── run.py            # 训练入口
│   │   ├── trainer.py        # 自定义Trainer
│   │   ├── lora_config.py    # LoRA配置
│   │   └── callbacks.py      # 训练回调
│   ├── evaluate/             # 评估模块
│   │   ├── eval.py           # 评估入口
│   │   ├── metrics.py        # 自定义指标
│   │   └── benchmark.py      # 标准基准测试
│   ├── inference/            # 推理部署
│   │   ├── serve.py          # vLLM推理服务
│   │   ├── merge_export.py   # 模型合并导出
│   │   └── quantize.py       # 模型量化
│   └── utils/                # 工具函数
│       ├── logging.py        # 日志配置
│       ├── config.py         # 配置解析
│       └── checkpoint.py     # 检查点管理
├── configs/                  # 训练配置文件
│   ├── llama3_8b_lora.yaml
│   ├── qwen2_7b_qlora.yaml
│   └── default_sft.yaml
├── scripts/                  # 实用脚本
│   ├── run_distributed.sh    # 分布式训练启动脚本
│   └── convert_to_gguf.sh    # GGUF转换脚本
├── tests/                    # 测试
├── docker/                   # Docker配置
├── requirements.txt
└── README.md
```

## 🔧 支持的模型与微调策略

### 基座模型支持

| 模型系列 | 参数量 | LoRA | QLoRA | Full SFT | DPO |
|----------|--------|------|-------|----------|-----|
| Llama 3 / 3.1 | 8B, 70B | ✅ | ✅ | ✅ | ✅ |
| Qwen 2 / 2.5 | 7B, 14B, 72B | ✅ | ✅ | ✅ | ✅ |
| Mistral | 7B | ✅ | ✅ | ✅ | ✅ |
| DeepSeek | 7B, 67B | ✅ | ✅ | ✅ | ✅ |
| ChatGLM | 6B | ✅ | ✅ | ✅ | ✅ |

### 微调策略对比

| 策略 | 显存需求 (7B) | 训练速度 | 效果 | 适用场景 |
|------|:-----------:|:------:|:----:|----------|
| **Full SFT** | ~60GB (4×A100) | 慢 | 最佳 | 领域深度适配 |
| **LoRA** | ~16GB (1×A100) | 快 | 优 | 通用微调 |
| **QLoRA** | ~10GB (1×RTX 3090) | 较快 | 良 | 消费级显卡 |
| **DPO** | ~20GB (1×A100) | 中 | 对齐优化 | 偏好对齐 |

## 📊 配置示例

```yaml
# configs/llama3_8b_lora.yaml
model:
  name: "meta-llama/Meta-Llama-3-8B"
  trust_remote_code: false
  use_flash_attention: true

training:
  output_dir: "./output/llama3-lora"
  num_epochs: 3
  per_device_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  warmup_ratio: 0.03
  max_seq_length: 2048
  save_steps: 500
  eval_steps: 500
  logging_steps: 10
  fp16: true
  deepspeed: null  # 单卡训练，多卡指定DeepSpeed配置

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules:
    - "q_proj"
    - "v_proj"
    - "k_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"

qlora:
  enabled: false
  bits: 4
  double_quant: true
  quant_type: "nf4"

dataset:
  train_file: "./data/processed/train.jsonl"
  eval_file: "./data/processed/eval.jsonl"
  format: "chatml"  # chatml / alpaca / sharegpt
```

## 🧪 测试

```bash
# 单元测试
pytest tests/ -v --cov=src

# 训练集成测试（小模型快速验证）
python -m src.train.run --config configs/test_smoke.yaml

# 评估基准测试
python -m src.evaluate.eval --benchmark "mmlu" --limit 10
```

## 📈 实验追踪

项目内置 MLflow 集成，自动记录：

```
实验记录：
├── 超参数 (learning_rate, batch_size, lora_r, ...)
├── 训练曲线 (loss, perplexity, learning_rate)
├── 评估指标 (accuracy, f1, bleu, rouge)
├── 模型产出 (adapter权重, 合并模型, ONNX导出)
└── 环境信息 (GPU型号, CUDA版本, 依赖版本)
```

## 🔍 项目亮点（面试展示）

1. **完整微调链路**：从数据处理→SFT/LoRA→DPO对齐→评估→部署的全流程
2. **模块化设计**：数据/训练/评估/推理四大模块解耦，易于扩展和维护
3. **生产级训练**：支持DeepSpeed ZeRO-3、梯度检查点、Flash Attention等优化
4. **多种微调策略**：SFT + LoRA + QLoRA + DPO，覆盖不同场景和资源预算
5. **高性能推理**：vLLM PagedAttention + 连续批处理，吞吐量提升10x+
6. **MLOps 实践**：MLflow实验追踪、模型版本管理、自动化评估

## 🤝 贡献指南

欢迎提交 Issue 和 PR！

## 📄 许可证

MIT License

---

<p align="center">
  <b>🔗 匹配 BOSS直聘 AI 岗位核心技能：PyTorch · LoRA/QLoRA · SFT · DPO · vLLM · DeepSpeed · 模型部署</b>
</p>
