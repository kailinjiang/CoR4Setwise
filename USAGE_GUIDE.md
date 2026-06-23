# Rankify Pipeline v3 使用指南

## 目录

- [整体架构](#整体架构)
- [文件说明](#文件说明)
- [快速开始：一键运行全流程](#快速开始一键运行全流程)
- [分步手动调用 Python 脚本](#分步手动调用-python-脚本)
  - [1. Ranking（排序）](#1-ranking排序)
  - [2. Merge-Shards（合并分片）](#2-merge-shards合并分片)
  - [3. Generate（生成答案）](#3-generate生成答案)
  - [4. Summarize（汇总结果）](#4-summarize汇总结果)
- [Shell 脚本配置详解](#shell-脚本配置详解)
- [输出目录结构](#输出目录结构)
- [常见场景示例](#常见场景示例)
- [支持的 Ranker 列表](#支持的-ranker-列表)
- [常见问题](#常见问题)

---

## 整体架构

Pipeline 分为 **3 个阶段**，串行执行：

```
阶段 1: Ranking（排序）
  对每个 reranker，把数据切成 N 份（N = GPU 数量），
  每个 GPU 并行处理一个分片，全部完成后合并。
      ┌─────────────────────────────────────────────────┐
      │  Ranker: rankllama                              │
      │  ├── GPU 0: shard 0 (数据的 1/4)                │
      │  ├── GPU 1: shard 1 (数据的 2/4)                │
      │  ├── GPU 2: shard 2 (数据的 3/4)                │
      │  ├── GPU 3: shard 3 (数据的 4/4)                │
      │  └── 合并 → ranker_cache.jsonl + ranker_eval    │
      └─────────────────────────────────────────────────┘
           ↓ 完成后进入下一个 ranker，直到 14 个全部跑完

阶段 2: Generation（生成答案）
  所有 ranking 完成后，把 reranker × generator 的组合
  分配到空闲 GPU 并行执行（GPU 池调度）。

阶段 3: Summarize（汇总）
  汇总所有结果到 all_rankers_summary.jsonl
```

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `run_jsonl_pipeline_v3.py` | Python 核心脚本，提供 4 个子命令：`rank`、`merge-shards`、`generate`、`summarize` |
| `run_pipeline_v3.sh` | Shell 调度脚本，自动编排上述 3 个阶段，管理多 GPU 并行 |

**关系**：`run_pipeline_v3.sh` 是"总调度"，它反复调用 `run_jsonl_pipeline_v3.py` 的各个子命令。

---

## 快速开始：一键运行全流程

**最简单的方式：直接运行 Shell 脚本，它会自动完成全部 3 个阶段。**

```bash
# 1. 先修改 run_pipeline_v3.sh 中的配置（见下方"配置详解"）
# 2. 直接运行
bash run_pipeline_v3.sh
```

脚本会自动：
1. 激活 Conda 环境
2. 对 14 个 ranker 逐一做数据并行排序（4 GPU 分片）
3. 对每个 ranker × 每个 generator 组合生成答案
4. 汇总所有结果

**运行前需要修改的最重要配置**（在 `run_pipeline_v3.sh` 顶部）：

```bash
# GPU 数量和 ID（根据你的机器调整）
NUM_GPUS=4
GPU_IDS=(0 1 2 3)

# 输入数据路径
INPUT_FILE="/你的路径/rankify_validation_10paragraphs.jsonl"

# 输出目录
OUTPUT_DIR="/你的路径/v3_output/output_50case"

# 处理条数："all" 表示全部，或写具体数字如 "100"
NUM_ENTRIES="50"

# Conda 环境名
CONDA_ENV="hf_download"
```

---

## 分步手动调用 Python 脚本

如果你不想用 Shell 脚本一键跑，也可以手动分步调用 Python 脚本。

### 1. Ranking（排序）

#### 1a. 单 GPU 直接跑一个 ranker（不分片，小数据量推荐）

```bash
# 在 GPU 0 上对 rankllama 排序全部数据
python run_jsonl_pipeline_v3.py rank \
    --reranker rankllama \
    --gpu 0 \
    --input /你的路径/input.jsonl \
    --output-dir /你的路径/output \
    --num-entries 50 \
    --top-k 5
```

**参数说明：**

| 参数 | 必填 | 说明 |
|------|------|------|
| `--reranker` | ✅ | ranker 名称，如 `rankllama`、`monot5` 等（见支持列表） |
| `--gpu` | ✅ | 使用哪个 GPU，如 `0`；多卡模型可写 `0,1` |
| `--input` | ❌ | 输入 JSONL 文件路径（有默认值） |
| `--output-dir` | ❌ | 输出目录（有默认值） |
| `--num-entries` | ❌ | 处理多少条数据，`all` 或具体数字（默认 `all`） |
| `--top-k` | ❌ | 排序后取前 K 篇文档给 generator（默认 5） |
| `--no-evaluate-ranker` | ❌ | 跳过 ranker 评估（分片模式下建议加上） |

#### 1b. 多 GPU 数据并行分片（大数据量推荐）

```bash
# 把数据切成 4 份，分别在 4 个 GPU 上并行跑同一个 ranker
# 需要开 4 个终端或后台进程：

# 终端 1：GPU 0 处理第 0 片
python run_jsonl_pipeline_v3.py rank \
    --reranker rankllama --gpu 0 \
    --shard-id 0 --num-shards 4 \
    --no-evaluate-ranker \
    --input /你的路径/input.jsonl \
    --output-dir /你的路径/output &

# 终端 2：GPU 1 处理第 1 片
python run_jsonl_pipeline_v3.py rank \
    --reranker rankllama --gpu 1 \
    --shard-id 1 --num-shards 4 \
    --no-evaluate-ranker \
    --input /你的路径/input.jsonl \
    --output-dir /你的路径/output &

# 终端 3：GPU 2 处理第 2 片
python run_jsonl_pipeline_v3.py rank \
    --reranker rankllama --gpu 2 \
    --shard-id 2 --num-shards 4 \
    --no-evaluate-ranker \
    --input /你的路径/input.jsonl \
    --output-dir /你的路径/output &

# 终端 4：GPU 3 处理第 3 片
python run_jsonl_pipeline_v3.py rank \
    --reranker rankllama --gpu 3 \
    --shard-id 3 --num-shards 4 \
    --no-evaluate-ranker \
    --input /你的路径/input.jsonl \
    --output-dir /你的路径/output &

# 等待全部完成
wait
```

**关键参数：**

| 参数 | 说明 |
|------|------|
| `--shard-id` | 当前进程处理第几片（从 0 开始） |
| `--num-shards` | 总共切几片（一般等于 GPU 数量） |
| `--no-evaluate-ranker` | 分片模式下**必须加**，因为每片数据不完整，评估没有意义 |

> 💡 **分片模式下不会跑评估**，评估会在合并阶段统一做。

### 2. Merge-Shards（合并分片）

多 GPU 分片排序全部完成后，需要把各分片结果合并成完整的 `ranker_cache.jsonl`，并在合并后运行评估。

```bash
python run_jsonl_pipeline_v3.py merge-shards \
    --reranker rankllama \
    --num-shards 4 \
    --output-dir /你的路径/output \
    --input /你的路径/input.jsonl \
    --num-entries 50 \
    --evaluate-ranker
```

**参数说明：**

| 参数 | 必填 | 说明 |
|------|------|------|
| `--reranker` | ✅ | 要合并哪个 ranker 的分片 |
| `--num-shards` | ✅ | 分片总数（要与 rank 阶段一致） |
| `--evaluate-ranker` | ❌ | 合并后运行评估（推荐加上） |
| `--no-cleanup` | ❌ | 合并后不删除分片文件（默认会删除） |

**合并后产出：**
- `{output_dir}/{reranker}/ranker_cache.jsonl` — 完整排序结果
- `{output_dir}/{reranker}/ranker_eval.json` — 评估指标

### 3. Generate（生成答案）

在排序完成后，用指定的 generator 模型基于排序后的上下文生成答案。

```bash
python run_jsonl_pipeline_v3.py generate \
    --reranker rankllama \
    --generator "meta-llama/Llama-3.1-8B-Instruct" \
    --gpu 0 \
    --input /你的路径/input.jsonl \
    --output-dir /你的路径/output \
    --num-entries 50 \
    --top-k 5 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.4
```

**参数说明：**

| 参数 | 必填 | 说明 |
|------|------|------|
| `--reranker` | ✅ | 使用哪个 ranker 的排序结果 |
| `--generator` | ✅ | generator 模型名，如 `meta-llama/Llama-3.1-8B-Instruct` |
| `--gpu` | ✅ | 用哪个 GPU |
| `--generator-method` | ❌ | 生成方法（默认 `basic-rag`） |
| `--generator-backend` | ❌ | 推理后端（默认 `vllm`，也可用 `huggingface`） |
| `--max-model-len` | ❌ | vLLM 最大模型长度（默认 4096） |
| `--gpu-memory-utilization` | ❌ | GPU 显存利用率（默认 0.4） |
| `--top-k` | ❌ | 取前 K 篇文档作为上下文（默认 5） |
| `--no-evaluate-metrics` | ❌ | 跳过生成质量评估 |
| `--max-tokens` | ❌ | 生成最大 token 数（默认 20） |
| `--temperature` | ❌ | 采样温度（默认 0） |

**前提条件：** 必须先完成对应 ranker 的排序阶段（`ranker_cache.jsonl` 必须存在）。

### 4. Summarize（汇总结果）

把所有 ranker 的结果汇总到一个文件中，方便对比分析。

```bash
python run_jsonl_pipeline_v3.py summarize \
    --input /你的路径/input.jsonl \
    --output-dir /你的路径/output \
    --num-entries 50
```

**可选参数：**

| 参数 | 说明 |
|------|------|
| `--rerankers` | 指定要汇总哪些 ranker（默认全部 14 个） |
| `--generators` | 指定要汇总哪些 generator（默认全部 2 个） |

**产出：** `{output_dir}/all_rankers_summary.jsonl`

---

## Shell 脚本配置详解

`run_pipeline_v3.sh` 的配置区域说明：

```bash
# ==================== 硬件配置 ====================
NUM_GPUS=4                    # 可用 GPU 数量
GPU_IDS=(0 1 2 3)             # GPU 编号列表（按实际情况修改）

# ==================== 数据路径 ====================
INPUT_FILE="/.../input.jsonl"  # 输入数据（JSONL 格式）
OUTPUT_DIR="/.../output"       # 输出根目录
NUM_ENTRIES="50"               # 处理条数："all" 或数字

# ==================== 环境配置 ====================
CONDA_ENV="hf_download"       # Conda 环境名（留空则不激活）

# ==================== Ranker 配置 ====================
TOP_K=5                        # 排序后取前 K 篇文档给 generator
EVALUATE_RANKER="true"         # 是否评估排序质量
TOP_K_FOR_EVAL="1 3 5 10"      # 评估时的 Top-K 值
NDCG_CUTS="3 5 10"             # NDCG 指标的 cut 值

# ==================== Generator 配置 ====================
GENERATOR_METHOD="basic-rag"   # 生成方法
GENERATOR_BACKEND="vllm"       # 推理后端（vllm 或 huggingface）
MAX_MODEL_LEN=4096             # vLLM 最大模型长度
GPU_MEMORY_UTILIZATION=0.4     # GPU 显存利用率

# ==================== 采样参数 ====================
MAX_TOKENS=20                  # 生成最大 token 数
TEMPERATURE=0                  # 采样温度（0 = 贪心解码）
TOP_P=0.9                      # Top-P 核采样
REPETITION_PENALTY=1.3         # 重复惩罚

# ==================== Ranker 列表 ====================
RERANKERS=(                    # 要跑的 ranker（可注释掉不需要的）
    "bge-reranker-large"
    "rankllama"
    # ...
)

# ==================== Generator 列表 ====================
GENERATORS=(                   # 要跑的 generator
    "meta-llama/Llama-3.1-8B-Instruct"
    "Qwen/Qwen3-8B"
)
```

### 💡 快速调整技巧

**只跑部分 ranker：** 在 `RERANKERS` 数组中注释掉不需要的即可：

```bash
RERANKERS=(
    # "bge-reranker-large"   # 注释掉 = 不跑
    "rankllama"
    "monot5"
)
```

**只跑 ranking 不跑 generation：** 在 Shell 脚本中注释掉阶段 2 和阶段 3 的代码块。

**只跑 2 张 GPU：**

```bash
NUM_GPUS=2
GPU_IDS=(0 1)
```

---

## 输出目录结构

运行完成后，输出目录结构如下：

```
output_dir/
├── rankllama/                          # 每个 ranker 一个目录
│   ├── ranker_cache.jsonl              # 排序结果缓存
│   ├── ranker_eval.json                # 排序评估指标（NDCG、Top-K 准确率）
│   ├── meta-llama_Llama-3.1-8B-Instruct/
│   │   ├── output.jsonl                # 生成结果（含原始数据 + 排序 + 生成答案 + 评分）
│   │   └── output_eval_summary.json    # 生成质量评估（EM、F1、Contains）
│   └── Qwen_Qwen3-8B/
│       ├── output.jsonl
│       └── output_eval_summary.json
├── monot5/
│   ├── ranker_cache.jsonl
│   ├── ranker_eval.json
│   └── .../
├── .../                                # 其他 ranker 目录
├── all_rankers_summary.jsonl           # 全部汇总
└── logs/                               # 运行日志
    ├── rank_rankllama_shard0.log       # 每个分片的排序日志
    ├── rank_rankllama_shard1.log
    ├── rank_rankllama_merge.log        # 合并日志
    └── gen_rankllama_Llama-3.1-8B-Instruct.log  # 生成日志
```

---

## 常见场景示例

### 场景 1：只跑一个 ranker 测试一下

```bash
# 单 GPU，不分片，50 条数据
python run_jsonl_pipeline_v3.py rank \
    --reranker monot5 \
    --gpu 0 \
    --num-entries 50

# 然后用 Llama 生成答案
python run_jsonl_pipeline_v3.py generate \
    --reranker monot5 \
    --generator "meta-llama/Llama-3.1-8B-Instruct" \
    --gpu 0 \
    --num-entries 50
```

### 场景 2：跑完 ranking 后只想重新跑 generation

如果 ranking 已经完成（`ranker_cache.jsonl` 存在），可以直接跑 generation：

```bash
# 删掉之前的生成结果（如果需要重新跑）
rm -rf /你的路径/output/rankllama/meta-llama_Llama-3.1-8B-Instruct/

# 重新生成
python run_jsonl_pipeline_v3.py generate \
    --reranker rankllama \
    --generator "meta-llama/Llama-3.1-8B-Instruct" \
    --gpu 0
```

### 场景 3：断点续跑

Pipeline 自带**断点续跑**机制：
- 如果 `ranker_cache.jsonl` 已存在 → 自动跳过该 ranker 的排序
- 如果 `output.jsonl` 已存在 → 自动跳过该 generator 的生成
- 如果某个分片已完成 → 自动跳过该分片

所以如果中途挂了，**直接重新运行 `bash run_pipeline_v3.sh`** 即可，它会自动从断点继续。

### 场景 4：想重新跑某个 ranker

```bash
# 删掉该 ranker 的缓存，然后重跑
rm -f /你的路径/output/rankllama/ranker_cache.jsonl
rm -f /你的路径/output/rankllama/ranker_eval.json

# 重新运行整个 pipeline，它只会重跑 rankllama
bash run_pipeline_v3.sh
```

### 场景 5：8 卡机器，用 8 卡并行

修改 Shell 脚本配置：

```bash
NUM_GPUS=8
GPU_IDS=(0 1 2 3 4 5 6 7)
```

或手动调用时指定 8 个分片：

```bash
for i in $(seq 0 7); do
    python run_jsonl_pipeline_v3.py rank \
        --reranker rankllama --gpu $i \
        --shard-id $i --num-shards 8 \
        --no-evaluate-ranker &
done
wait

python run_jsonl_pipeline_v3.py merge-shards \
    --reranker rankllama --num-shards 8 --evaluate-ranker
```

---

## 支持的 Ranker 列表

共 **14 个** Ranker，涵盖不同技术路线：

| 名称 | 类型 | 方法 | 说明 |
|------|------|------|------|
| `bge-reranker-large` | Cross-Encoder | `transformer_ranker` | BGE 交叉编码器 |
| `rankllama` | Cross-Encoder | `rankllama` | RankLLaMA（LoRA） |
| `rankvicuna` | Listwise (vLLM) | `vicuna_reranker` | RankVicuna 7B |
| `rankzephyr` | Listwise (vLLM) | `zephyr_reranker` | RankZephyr 7B |
| `rankgpt` | Listwise (GPT) | `rankgpt` | RankGPT（基于 LLaMA） |
| `monot5` | Pointwise | `monot5` | MonoT5 3B |
| `rankt5` | Listwise | `rankt5` | RankT5 3B |
| `rank4gen` | Set Selection | `rank4gen` | Rank4Gen（DPO-Qwen3-8B）|
| `setr` | Set Selection | `setr` | SETR（Qwen3-8B）|
| `reasonrank-7b` | Listwise + Reasoning | `reasonrank` | ReasonRank 7B |
| `rearank-7b` | Listwise + Thinking | `rearank` | Rearank 7B |
| `setwise-sft-7b` | Setwise HeapSort | `rankr1` | Setwise-SFT 7B |
| `rank1-7b` | Pointwise + Logprobs | `rank1` | Rank1 7B |
| `rankr1-7b` | Setwise HeapSort + CoT | `rankr1` | Rank-R1 7B |

> **注意：** `rank4gen` 和 `setr` 是 **Set Selection** 类型（输出选中的文档子集），其余是 **Ranking** 类型（输出排序后的完整列表）。

---

## 常见问题

### Q: 跑到一半 OOM 了怎么办？

在 `rankify/config/reranker_presets.py` 中调低对应 ranker 的 `gpu_memory_utilization`（如从 0.4 降到 0.3）。

### Q: 如何查看某个 ranker 的排序日志？

```bash
cat /你的路径/output/logs/rank_rankllama_shard0.log
```

### Q: 怎么知道哪些 ranker 已经跑完了？

```bash
# 查看哪些 ranker 目录下有 ranker_cache.jsonl
ls /你的路径/output/*/ranker_cache.jsonl
```

### Q: `--gpu "0,1"` 是什么意思？

表示模型使用 **Tensor Parallelism**（模型并行），将模型拆分到 GPU 0 和 GPU 1 上。这和数据并行（`--shard-id`）是不同的概念：
- **数据并行**（`--shard-id`）：同一个模型，不同数据
- **模型并行**（`--gpu "0,1"`）：同一份数据，模型跨卡

### Q: 输入 JSONL 的数据格式是什么？

每行一个 JSON 对象，必须包含以下字段：

```json
{
    "question": "问题文本",
    "answer": "正确答案",
    "docs": [
        {"original_id": 1, "doc": "文档内容1"},
        {"original_id": 2, "doc": "文档内容2"},
        ...
    ],
    "context": {"title": ["标题1", "标题2", ...]},
    "supporting_facts": {"title": ["支撑事实标题1", ...]}
}
```

其中 `context`、`supporting_facts` 为可选字段，用于评估排序质量。
