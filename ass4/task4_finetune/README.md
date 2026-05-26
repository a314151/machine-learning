# Task 4: LoRA Fine-Tuning

用古典中文风格的机器学习概念语料，对预训练语言模型进行 LoRA 微调，使模型学会以半文言风格解释 ML 概念。

## 目录结构

```
task4_finetune/
  train_lora.py          # LoRA 微调脚本
  generate_compare.py    # base vs fine-tuned 生成对比脚本
  requirements.txt       # 依赖
  README.md
  data/
    domain_corpus.txt    # 训练语料（已含30段示例，请继续补充）
  outputs/
    loss_log.csv         # 训练 loss 记录
    loss_curve.png       # loss 曲线图
    comparison.md        # base/fine-tuned 生成对比
  checkpoints/
    task4_lora/          # 保存的 LoRA adapter + tokenizer
```

## 1. 安装依赖

```bash
conda create -n task4 python=3.10
conda activate task4
pip install -r requirements.txt
```

核心依赖：transformers, datasets, accelerate, peft, torch, matplotlib, pandas, sentencepiece

## 2. 准备 domain_corpus.txt

`data/domain_corpus.txt` 已包含 30 多段古典中文风格的 ML 概念解释。请继续在文件末尾补充语料，建议总量 50-70 段，让微调后的风格差异更明显。

- 每段 100-180 个中文字符
- 段落之间空一行
- 以 `#` 开头的行为注释，不会被训练

### 模型选择

默认使用 `Qwen/Qwen2.5-0.5B`。当前 LoRA target modules 按 Qwen2.5 结构设置，不建议直接替换成 `gpt2` 或 `distilgpt2`；如果要换模型，需要同步修改 `train_lora.py` 中的 `target_modules`。

## 3. 运行训练

```bash
CUDA_VISIBLE_DEVICES=0 python train_lora.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --data_path data/domain_corpus.txt \
    --output_dir checkpoints/task4_lora \
    --epochs 3 \
    --batch_size 2 \
    --warmup_steps 0 \
    --learning_rate 2e-4
```

训练完成后：
- LoRA adapter 保存至 `checkpoints/task4_lora/`
- Loss 日志保存至 `outputs/loss_log.csv`
- Loss 曲线保存至 `outputs/loss_curve.png`

### 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_name` | `Qwen/Qwen2.5-0.5B` | 预训练模型名 |
| `--data_path` | `data/domain_corpus.txt` | 训练语料路径 |
| `--output_dir` | `checkpoints/task4_lora` | adapter 保存目录 |
| `--epochs` | 3 | 训练轮数 |
| `--batch_size` | 2 | 每卡 batch size |
| `--learning_rate` | 2e-4 | 学习率 |
| `--warmup_steps` | 0 | 小数据训练建议不使用或少量 warmup |
| `--max_seq_length` | 512 | 最大序列长度 |
| `--lora_r` | 8 | LoRA rank |
| `--gradient_accumulation_steps` | 4 | 梯度累积步数 |

## 4. 运行生成对比

```bash
CUDA_VISIBLE_DEVICES=0 python generate_compare.py \
    --model_name Qwen/Qwen2.5-0.5B \
    --adapter_dir checkpoints/task4_lora \
    --output_path outputs/comparison.md
```

脚本会：
1. 加载 base model 和 fine-tuned model（含 LoRA adapter）
2. 对 5 个预设续写 prompt 分别生成文本
3. 将对比结果以 Markdown 表格写入 `outputs/comparison.md`

## 5. 报告中应展示的结果

- **领域和数据集说明**：古典中文风格 ML 概念解释语料库，数量、来源
- **微调设置**：模型名、LoRA 参数（r, alpha, dropout）、学习率、epochs、batch size 等
- **Loss 曲线**：`outputs/loss_curve.png`
- **Base vs Fine-tuned 生成对比**：`outputs/comparison.md` 中的表格
- **分析讨论**：fine-tuned 模型是否学会了古典中文风格、loss 是否收敛等

## 注意事项

- 本代码仅使用 1 张 GPU（通过 `CUDA_VISIBLE_DEVICES=0` 指定）
- 训练使用 bf16 混合精度，适配 A100 GPU
- 不使用 wandb，所有日志本地保存
- 不使用多卡分布式训练
