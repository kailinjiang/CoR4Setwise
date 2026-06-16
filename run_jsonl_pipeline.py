"""
Rankify JSONL 流水线脚本

流程：
1. 读取 JSONL 文件，每行包含：question, answer, docs（含 original_id 和 doc）
2. 使用 docs 字段中的 doc 内容构建 Rankify Document 对象
3. 使用指定的 reranker 对 docs 进行重排序，保存每个 doc 的 rank 排名
4. 选取 top-k 个 doc 作为生成上下文
5. 使用指定的 generator 生成答案
6. 将新字段（ranked_docs, generated_answer）追加到原始数据并保存为 JSONL
"""

import json
import torch
import math
import os
from typing import List, Dict, Any
from tqdm import tqdm


from rankify.dataset.dataset import Document, Question, Answer, Context
from rankify.models.reranking import Reranking
from rankify.generator.generator import Generator
from rankify.metrics.metrics import Metrics  # 新增：导入评估模块

# ============================================================
# 设置 HuggingFace 缓存目录 & Token 认证
# ============================================================
os.environ["HF_HOME"] = "/cfs_cloud_code/jiangkailin/Rankify_model_data/huggingface"
os.environ["HF_HUB_CACHE"] = "/cfs_cloud_code/jiangkailin/Rankify_model_data/huggingface/hub"
# os.environ["HF_TOKEN"] = "your_hf_token_here"  # Set via environment variable

# ============================================================
# 参数配置（直接写死，按需修改）
# ============================================================

# 输入输出路径
# INPUT_FILE = "/cfs_cloud_code/jiangkailin/dataset/SetwiseEval/processed_data/hotpot_qa/new_question_rankify_validation_10paragraphs.jsonl"

INPUT_FILE = "/cfs_cloud_code/jiangkailin/dataset/SetwiseEval/processed_data/hotpot_qa/rankify_validation_10paragraphs.jsonl"

OUTPUT_DIR = "/cfs_cloud_code/jiangkailin/dataset/SetwiseEval/output_data"  # 输出基础目录
OUTPUT_FILENAME = "output.jsonl"                                  # 输出文件名

# 处理条数控制：填数字（如 5）表示只处理前5条；填 "all" 表示处理所有数据
NUM_ENTRIES = "5"

# Reranker 配置
# 可选的重排序方法（RERANKER_METHOD）：
#   "rankt5"                 - RankT5 排序模型
#   "monot5"                 - MonoT5 逐点排序
#   "duot5"                  - DuoT5 成对排序
#   "flashrank"              - FlashRank 轻量排序
#   "colbert"                - ColBERT 排序
#   "monobert"               - MonoBERT 排序
#   "sentence_transformer"   - Sentence Transformer 排序
#   "transformer_ranker"     - Transformer Ranker
#   "incontext"              - In-Context Reranking
#   "llm_layerwise"          - LLM Layer-Wise Ranking
#   "prp"                    - PRP 成对排序
#   "rankllama"              - RankLLaMA 排序
#   "random"                 - 随机排序（用于测试）
# ---- Reranker 预设组合字典 ----
# 每个 key 是一个简短名称，value 包含 method、model_name 以及可能的额外参数
RERANKER_PRESETS = {
    "bge-reranker-large": {
        "method": "transformer_ranker",
        "model_name": "bge-reranker-large",
    },
    "rankllama": {
        "method": "rankllama",
        "model_name": "rankllama-v1-7b-lora-passage",
    },
    "rankvicuna": {
        "method": "vicuna_reranker",
        "model_name": "rank_vicuna_7b_v1",
        "extra_kwargs": {"vllm_batched": True, "gpu_memory_utilization": 0.4},
    },
    "rankzephyr": {
        "method": "zephyr_reranker",
        "model_name": "rank_zephyr_7b_v1_full",
        "extra_kwargs": {"vllm_batched": True, "gpu_memory_utilization": 0.4},
    },
    "rankgpt": {
        "method": "rankgpt",
        "model_name": "llamav3.1-8b",
    },
    "monot5": {
        "method": "monot5",
        "model_name": "monot5-3b-msmarco-10k",
    },
    "rankt5": {
        "method": "rankt5",
        "model_name": "rankt5-base",
    },
    "rank4gen": {
        "method": "rank4gen",
        "model_name": "/cfs_cloud_code/jiangkailin/Rankify_model_data/modelscope/JohnnyFan/Rank4Gen-DPO-Qwen3-8B",
        "extra_kwargs": {
            "downstream_model": "Qwen2.5-7B-Instruct",
            "lang": "en",
            "mode": "index",
            "top_k": 0,
            "num_gpus": 4,
            "gpu_memory_utilization": 0.9,
            "vllm_batched": True,
        },
    },
    "setr": {
        "method": "setr",
        "model_name": "/cfs_cloud_code/jiangkailin/Rankify_model_data/modelscope/JohnnyFan/SETR-Qwen3-8B",
        "extra_kwargs": {
            "prompt_mode": "selection_IRI",  # "selection_IRI", "selection_woIRI", "selection_only"
            "top_k": 10,
            "max_passages": 20,
            "num_gpus": 4,
            "gpu_memory_utilization": 0.9,
            "vllm_batched": True,
            "context_size": 20480,
        },
    },
    "reasonrank": {
        "method": "reasonrank",
        "model_name": "/cfs_cloud_code/jiangkailin/Rankify_model_data/huggingface/hub/reasonrank-7b",  # 改为你的模型路径
        "extra_kwargs": {
            "prompt_mode": "reasoning",  # "reasoning", "standard", "qwen3"
            "window_size": 20,
            "step_size": 10,
            "max_passage_length": 100,
            "reasoning_max_tokens": 3172,
            "context_size": 32768,
            "num_gpus": 4,
            "vllm_batched": True,
            "gpu_memory_utilization": 0.9,
        },
    },
}



# ============ 选择要使用的 reranker（改这一行即可切换） ============
RERANKER_CHOICE = "setr"
# 可选值: "bge-reranker-large", "rankllama", "rankvicuna", "rankzephyr",
#         "rankgpt", "rankt5", "rank4gen", "monot5", "setr", "reasonrank"

# 从字典中取出对应配置
_reranker_cfg = RERANKER_PRESETS[RERANKER_CHOICE]
RERANKER_METHOD = _reranker_cfg["method"]
RERANKER_MODEL = _reranker_cfg["model_name"]

# Generator 配置
# 可选的生成方法（GENERATOR_METHOD）：
#   "basic-rag"              - 基础 RAG：检索 + 拼接上下文 + 生成（通用问答）
#   "zero-shot"              - 零样本：不使用上下文，仅靠模型自身知识
#   "chain-of-thought-rag"   - 思维链 RAG：让模型逐步推理后再生成答案（适合复杂多步推理）
#   "self-consistency-rag"   - 自一致性 RAG：生成多个答案，投票选最一致的（提高鲁棒性）
#   "react-rag"              - ReAct RAG：交替推理和动作（适合多跳问答、Agent 场景）
#   "fid"                    - Fusion-in-Decoder：每个段落独立编码，解码时融合（需 backend="fid"）
#   "in-context-ralm"        - In-Context RALM：检索增强语言建模
GENERATOR_METHOD = "basic-rag"      # 生成方法
GENERATOR_MODEL = "Qwen/Qwen2.5-7B-Instruct"  # 生成模型名称
# 可选值: "meta-llama/Llama-3.1-8B", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3.5-9B",



GENERATOR_BACKEND = "vllm"          # 生成后端（vllm / huggingface / openai）
MAX_MODEL_LEN = 4096              # vllm 最大模型长度（序列最大token数，必须大于 prompt+输出 的总长度）
GPU_MEMORY_UTILIZATION = 0.4        # vllm GPU显存利用率（0.0~1.0），默认0.9会预分配90%显存
                                    # 7B模型FP16约14GB权重，0.5 ≈ 47.5GB 足够用了

# 流水线配置
TOP_K = 3                           # 重排序后选取前 K 个上下文用于生成

# 评估配置
EVALUATE_METRICS = True             # 是否进行生成端评估
SAVE_INDIVIDUAL_SCORES = True       # 是否保存每个样本的详细评分
EVALUATE_RANKER = True              # 新增：是否进行ranker评估
TOP_K_FOR_EVAL = [1, 3, 5, 10]     # 新增：ranker评估的K值列表
NDCG_CUTS = [3, 5, 10]             # 新增：NDCG@k的k值列表

# vLLM 采样参数（控制生成行为）
SAMPLING_PARAMS = {
    "max_tokens": 20,               # 最大生成 token 数（短答案任务建议 64~128）
    "temperature": 0,             # 采样温度（越低越确定性，0 = 贪心解码）
    "top_p": 0.9,                   # 核采样参数
    # "top_k": 50,                  # Top-K 采样（可选）
    # "repetition_penalty": 1.1,    # 重复惩罚（可选）
    # "stop": ["\n"],              # 停止符（可选，遇到换行就停止）
}


# ============================================================
# 工具函数
# ============================================================

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """读取 JSONL 文件，返回字典列表"""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict[str, Any]], file_path: str):
    """将字典列表保存为 JSONL 文件"""
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def convert_entry_to_document(entry: Dict[str, Any]) -> Document:
    """
    将 JSONL 条目转换为 Rankify Document 对象。

    使用 docs 字段中的 original_id 和 doc 来构建 Context 列表。
    """
    question_text = entry["question"]
    answer_text = entry.get("answer", "")

    # 从 docs 字段构建 contexts
    docs_list = entry["docs"]
    contexts = []
    for doc_item in docs_list:
        contexts.append(Context(
            id=str(doc_item["original_id"]),
            title="",  # docs 字段中没有 title，留空
            text=doc_item["doc"],
            score=0.0
        ))

    # 如果原始数据有 context.title，尝试用它来填充 title
    if "context" in entry and "title" in entry["context"]:
        titles = entry["context"]["title"]
        for i, ctx in enumerate(contexts):
            if i < len(titles):
                ctx.title = titles[i]

    doc = Document(
        question=Question(question_text),
        answers=Answer(answer_text),
        contexts=contexts
    )
    return doc


def main():
    # ============================================================
    # 动态构建输出路径: OUTPUT_DIR / <ranker_model> / <generator_model> / OUTPUT_FILENAME
    # ============================================================
    # 将模型名中的 "/" 替换为 "_"，避免路径问题
    ranker_dir_name = RERANKER_MODEL.replace("/", "_")
    generator_dir_name = GENERATOR_MODEL.replace("/", "_")
    output_subdir = os.path.join(OUTPUT_DIR, ranker_dir_name, generator_dir_name)
    os.makedirs(output_subdir, exist_ok=True)
    OUTPUT_FILE = os.path.join(output_subdir, OUTPUT_FILENAME)

    print("=" * 60)
    print("Rankify JSONL 流水线")
    print("=" * 60)
    print(f"  输入文件:    {INPUT_FILE}")
    print(f"  输出目录:    {output_subdir}")
    print(f"  输出文件:    {OUTPUT_FILE}")
    print(f"  处理条数:    {NUM_ENTRIES}")
    print(f"  Top-K:       {TOP_K}")
    print(f"  重排序器:    {RERANKER_METHOD} / {RERANKER_MODEL}")
    print(f"  生成器:      {GENERATOR_METHOD} / {GENERATOR_MODEL} ({GENERATOR_BACKEND})")
    print(f"  生成端评估:  {'开启' if EVALUATE_METRICS else '关闭'}")
    print(f"  Ranker评估:  {'开启' if EVALUATE_RANKER else '关闭'}")
    print()

    # ============================================================
    # 第一步：加载 JSONL 数据
    # ============================================================
    print("[第一步] 加载 JSONL 数据...")
    raw_data = load_jsonl(INPUT_FILE)
    total_count = len(raw_data)
    print(f"  文件共 {total_count} 条数据")

    # 根据 NUM_ENTRIES 参数决定处理多少条
    if NUM_ENTRIES == "all":
        process_data = raw_data
    else:
        num = int(NUM_ENTRIES)
        process_data = raw_data[:num]
    print(f"  本次处理 {len(process_data)} 条数据")

    # ============================================================
    # 第二步：转换为 Rankify Document 对象
    # ============================================================
    print("[第二步] 转换为 Rankify Document 对象...")
    documents = [convert_entry_to_document(entry) for entry in process_data]
    print(f"  已转换 {len(documents)} 个文档")
    print(f"  示例: Q='{documents[0].question.question}', 上下文数量={len(documents[0].contexts)}")

    # ============================================================
    # 第三步：重排序
    # ============================================================
    print(f"\n[第三步] 初始化重排序器 ({RERANKER_CHOICE}: {RERANKER_METHOD}/{RERANKER_MODEL})...")
    # 从预设字典中获取额外参数（如 rank4gen 的 api_base 等），没有则为空
    _extra = _reranker_cfg.get("extra_kwargs", {})
    reranker = Reranking(  # type: ignore[arg-type]
        method=RERANKER_METHOD,
        model_name=RERANKER_MODEL,
        **_extra
    )

    print("  正在重排序...")
    import time
    rerank_start_time = time.time()
    reranked_documents = reranker.rank(documents)
    rerank_elapsed = time.time() - rerank_start_time
    print(f"  重排序完成！耗时: {rerank_elapsed:.1f}秒 ({rerank_elapsed/len(documents):.2f}秒/样本)")

    # ============================================================
    # 第四步：保存排序结果 & 选取 top-k 上下文
    # ============================================================
    print(f"\n[第四步] 保存排序结果，选取 top-{TOP_K} 上下文用于生成...")
    for entry, doc in zip(process_data, reranked_documents):
        # 获取重排序后的上下文（按 score 降序排列）
        ranked_ctxs = doc.reorder_contexts if doc.reorder_contexts else doc.contexts

        # 保存每个 doc 的 rank 排序信息到 ranked_docs 字段
        entry["ranked_docs"] = []
        for rank_pos, ctx in enumerate(ranked_ctxs):
            entry["ranked_docs"].append({
                "rank": rank_pos + 1,           # 排名（从1开始）
                "original_id": int(ctx.id) if ctx.id is not None else None,
                "score": ctx.score,
                "doc": ctx.text
            })

        # 用 top-k 替换 contexts，供生成器使用
        doc.contexts = ranked_ctxs[:TOP_K]

    # ============================================================
    # 第五步：Ranker阶段评估（修复版）
    # ============================================================
    if EVALUATE_RANKER:
        print(f"\n[第五步] 计算Ranker评估指标（简化版）...")
        
        # 准备评估用的Document对象
        eval_documents = []
        for entry, doc in zip(process_data, reranked_documents):
            # 恢复完整的contexts用于评估
            full_contexts = []
            
            # 优先使用 supporting_facts 来判定文档相关性
            # supporting_facts.title 包含了支撑事实对应的段落标题
            supporting_titles = set()
            if "supporting_facts" in entry and "title" in entry["supporting_facts"]:
                supporting_titles = set(entry["supporting_facts"]["title"])
            
            # 获取 context.title 列表，用于将 original_id 映射到标题
            context_titles = []
            if "context" in entry and "title" in entry["context"]:
                context_titles = entry["context"]["title"]
            
            for doc_item in entry["docs"]:
                doc_id = str(doc_item["original_id"])
                doc_text = doc_item["doc"]
                original_idx = doc_item["original_id"]  # 文档在原始列表中的索引
                
                has_answer = False
                
                # 方法1: 通过 supporting_facts 的 title 判定（最准确）
                if supporting_titles and context_titles:
                    # 用 original_id 作为索引获取该文档对应的标题
                    if original_idx < len(context_titles):
                        doc_title = context_titles[original_idx]
                        # 使用子串匹配：supporting_facts title 可能是 context title 的子串或反之
                        # 例如 supporting_facts 中是 "Ed Wood"，context 中是 "Ed Wood (film)"
                        doc_title_lower = doc_title.lower()
                        for sf_title in supporting_titles:
                            sf_title_lower = sf_title.lower()
                            if sf_title_lower == doc_title_lower or \
                               sf_title_lower in doc_title_lower or \
                               doc_title_lower in sf_title_lower:
                                has_answer = True
                                break
                
                # 方法2: 如果没有 supporting_facts，回退到答案字符串匹配
                if not supporting_titles:
                    correct_answer = entry.get("answer", "")
                    if correct_answer:
                        answer_lower = correct_answer.lower()
                        doc_lower = doc_text.lower()
                        
                        if answer_lower in doc_lower:
                            has_answer = True
                        elif len(answer_lower) > 3:
                            answer_words = answer_lower.split()
                            for word in answer_words:
                                if len(word) > 3 and word in doc_lower:
                                    has_answer = True
                                    break
                
                full_contexts.append(Context(
                    id=doc_id,
                    title=context_titles[original_idx] if original_idx < len(context_titles) else "",
                    text=doc_text,
                    score=0.0,
                    has_answer=has_answer
                ))
            
            eval_doc = Document(
                question=doc.question,
                answers=Answer([entry.get("answer", "")]),
                contexts=full_contexts
            )
            eval_documents.append(eval_doc)

        # 初始化评估器
        metrics = Metrics(eval_documents)
        
        # 1. 计算重排序前的Top-K指标
        print("  计算重排序前Top-K指标...")
        retrieval_before = metrics.calculate_retrieval_metrics(
            ks=TOP_K_FOR_EVAL, 
            use_reordered=False
        )
        
        # 2. 计算重排序后的Top-K指标
        print("  计算重排序后Top-K指标...")
        retrieval_after = metrics.calculate_retrieval_metrics(
            ks=TOP_K_FOR_EVAL, 
            use_reordered=True
        )
        
        # 3. 简化版NDCG计算（避免TREC依赖）
        print("  计算简化版NDCG指标...")
        ndcg_results = {}
        
        # 为每个样本计算NDCG
        for k in NDCG_CUTS:
            ndcg_scores_per_k = []
            for doc in eval_documents:
                # 获取重排序后的上下文
                reranked_ctxs = doc.reorder_contexts if doc.reorder_contexts else doc.contexts
                
                # 计算理想排序（按has_answer降序）
                ideal_ranking = sorted(doc.contexts, key=lambda x: x.has_answer, reverse=True)
                
                # 计算实际排序的DCG
                actual_dcg = 0.0
                for pos, ctx in enumerate(reranked_ctxs[:k]):
                    relevance = 1.0 if ctx.has_answer else 0.0
                    actual_dcg += relevance / math.log2(pos + 2)  # pos+2因为排名从0开始
                
                # 计算理想排序的DCG
                ideal_dcg = 0.0
                for pos, ctx in enumerate(ideal_ranking[:k]):
                    relevance = 1.0 if ctx.has_answer else 0.0
                    ideal_dcg += relevance / math.log2(pos + 2)
                
                # 计算NDCG
                if ideal_dcg > 0:
                    ndcg = actual_dcg / ideal_dcg
                else:
                    ndcg = 0.0
                
                ndcg_scores_per_k.append(ndcg)
            
            # 平均NDCG
            avg_ndcg = sum(ndcg_scores_per_k) / len(ndcg_scores_per_k) if ndcg_scores_per_k else 0.0
            ndcg_results[f"ndcg@{k}"] = avg_ndcg
        
        # 4. 为每个样本计算ranker相关指标
        print("  为每个样本计算ranker评估指标...")
        
        # 先为每个样本计算NDCG
        sample_ndcg_scores = {}
        for k in NDCG_CUTS:
            sample_ndcg_scores[k] = []
        
        for doc_idx, doc in enumerate(eval_documents):
            # 获取重排序后的上下文
            reranked_ctxs = doc.reorder_contexts if doc.reorder_contexts else doc.contexts
            
            # 计算理想排序（按has_answer降序）
            ideal_ranking = sorted(doc.contexts, key=lambda x: x.has_answer, reverse=True)
            
            # 为每个k值计算NDCG
            for k in NDCG_CUTS:
                # 计算实际排序的DCG
                actual_dcg = 0.0
                for pos, ctx in enumerate(reranked_ctxs[:k]):
                    relevance = 1.0 if ctx.has_answer else 0.0
                    actual_dcg += relevance / math.log2(pos + 2)  # pos+2因为排名从0开始
                
                # 计算理想排序的DCG
                ideal_dcg = 0.0
                for pos, ctx in enumerate(ideal_ranking[:k]):
                    relevance = 1.0 if ctx.has_answer else 0.0
                    ideal_dcg += relevance / math.log2(pos + 2)
                
                # 计算NDCG
                if ideal_dcg > 0:
                    ndcg = actual_dcg / ideal_dcg
                else:
                    ndcg = 0.0
                
                sample_ndcg_scores[k].append(ndcg)
        
        # 为每个样本计算top-k accuracy（重排序后）
        sample_top_k_accuracy = {}
        for k_val in TOP_K_FOR_EVAL:
            sample_top_k_accuracy[k_val] = []
        
        for doc_idx, doc in enumerate(eval_documents):
            reranked_ctxs = doc.reorder_contexts if doc.reorder_contexts else doc.contexts
            for k_val in TOP_K_FOR_EVAL:
                # 检查重排序后的top-k中是否包含正确答案
                hit = any(ctx.has_answer for ctx in reranked_ctxs[:k_val])
                sample_top_k_accuracy[k_val].append(1.0 if hit else 0.0)
        
        for i, (entry, doc) in enumerate(zip(process_data, reranked_documents)):
            # 获取重排序前后的排名信息
            original_ranking = {ctx.id: idx for idx, ctx in enumerate(doc.contexts)}
            reranked_ctxs = doc.reorder_contexts if doc.reorder_contexts else doc.contexts
            reranked_ranking = {ctx.id: idx for idx, ctx in enumerate(reranked_ctxs)}
            
            # 计算每个doc的排名变化
            rank_changes = []
            for doc_item in entry["docs"]:
                doc_id = str(doc_item["original_id"])
                original_rank = original_ranking.get(doc_id, len(original_ranking))
                reranked_rank = reranked_ranking.get(doc_id, len(reranked_ranking))
                rank_change = original_rank - reranked_rank  # 正数表示排名提升
                
                rank_changes.append({
                    "original_id": doc_item["original_id"],
                    "original_rank": original_rank + 1,  # 从1开始计数
                    "reranked_rank": reranked_rank + 1,
                    "rank_change": rank_change,
                    "rank_improvement": rank_change > 0  # 是否排名提升
                })
            
            # 计算样本级别的ranker指标
            correct_answer = entry.get("answer", "")
            has_answer_in_top_k = False
            
            # 检查重排序后的top-k中是否包含正确答案
            for ctx in reranked_ctxs[:TOP_K]:
                if ctx.has_answer:
                    has_answer_in_top_k = True
                    break
            
            # 计算排名提升的文档数
            improved_docs = sum([1 for rc in rank_changes if rc["rank_improvement"]])
            avg_improvement = sum([rc["rank_change"] for rc in rank_changes]) / len(rank_changes) if rank_changes else 0
            
            # 保存样本级别的NDCG指标
            ndcg_metrics = {}
            for k in NDCG_CUTS:
                ndcg_value = sample_ndcg_scores[k][i] if i < len(sample_ndcg_scores[k]) else 0.0
                ndcg_metrics[f"ndcg@{k}"] = ndcg_value
            
            # 保存样本级别的top-k accuracy（重排序后）
            top_k_acc_after = {}
            for k_val in TOP_K_FOR_EVAL:
                top_k_acc_after[f"top_{k_val}"] = sample_top_k_accuracy[k_val][i] * 100
            
            # 保存到每个样本中
            entry["ranker_evaluation"] = {
                "has_answer_in_top_k": has_answer_in_top_k,
                "top_k_used": TOP_K,
                "top_k_accuracy_after": top_k_acc_after,
                "ndcg_metrics": ndcg_metrics,
                "rank_changes": rank_changes,
                "reranking_effectiveness": {
                    "top_k_hit": has_answer_in_top_k,
                    "average_rank_improvement": avg_improvement,
                    "documents_with_improved_rank": improved_docs,
                    "total_documents": len(rank_changes)
                }
            }

        # 保存ranker评估结果
        ranker_evaluation = {
            "total_samples": len(process_data),
            "top_k_values": TOP_K_FOR_EVAL,
            "ndcg_cuts": NDCG_CUTS,
            "before_reranking": retrieval_before,
            "after_reranking": retrieval_after,
            "ndcg_metrics": ndcg_results,
            "improvement": {}
        }
        
        # 计算改进幅度
        for k in TOP_K_FOR_EVAL:
            key = f"top_{k}"
            if key in retrieval_before and key in retrieval_after:
                improvement = retrieval_after[key] - retrieval_before[key]
                ranker_evaluation["improvement"][key] = improvement
        
        # 保存评估摘要到单独文件
        ranker_eval_file = OUTPUT_FILE.replace(".jsonl", "_ranker_eval.json")
        with open(ranker_eval_file, "w", encoding="utf-8") as f:
            json.dump(ranker_evaluation, f, ensure_ascii=False, indent=2)
        print(f"  Ranker评估摘要已保存到: {ranker_eval_file}")
        
        
        # 显示评估结果
        print("\n  === Ranker评估结果 ===")
        print("  重排序前Top-K指标:")
        for k in TOP_K_FOR_EVAL:
            key = f"top_{k}"
            print(f"    {key}: {retrieval_before.get(key, 0):.2f}%")
        
        print("  重排序后Top-K指标:")
        for k in TOP_K_FOR_EVAL:
            key = f"top_{k}"
            print(f"    {key}: {retrieval_after.get(key, 0):.2f}%")
        
        if ndcg_results:
            print("  NDCG@k指标:")
            for metric, score in ndcg_results.items():
                print(f"    {metric}: {score:.4f}")

        # 显示样本级别的ranker指标统计
        total_with_answer_in_top_k = sum([1 for entry in process_data if entry.get("ranker_evaluation", {}).get("has_answer_in_top_k", False)])
        print(f"\n  样本级别Ranker指标:")
        print(f"    正确答案在Top-{TOP_K}中的样本数: {total_with_answer_in_top_k}/{len(process_data)} ({total_with_answer_in_top_k/len(process_data)*100:.1f}%)")

    # ============================================================
    # 释放 Ranker 显存（vLLM 引擎不会自动释放预分配的显存）
    # ============================================================
    import gc
    print("\n  释放 Ranker 显存...")
    # 尝试显式关闭 vLLM 引擎（引用链: reranker.ranker._reranker._llm）
    try:
        _llm_obj = getattr(reranker, 'ranker', None)
        if _llm_obj is not None:
            _inner = getattr(_llm_obj, '_reranker', None)
            if _inner is not None:
                _vllm = getattr(_inner, '_llm', None)
                if _vllm is not None and hasattr(_vllm, 'llm_engine'):
                    _vllm.llm_engine.model_executor.shutdown()
                    del _vllm
                del _inner
            del _llm_obj
    except Exception as e:
        print(f"  (清理 vLLM 引擎时出现非致命错误: {e})")
    del reranker
    gc.collect()
    # 销毁 vLLM 的分布式进程组，彻底释放显存
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel
        destroy_model_parallel()
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print(f"  显存已释放。当前 GPU 已分配: {torch.cuda.memory_allocated()/1024**3:.2f} GB, 已预留: {torch.cuda.memory_reserved()/1024**3:.2f} GB")

    # ============================================================
    # 第六步：生成答案
    # ============================================================
    step_num = "第五" if not EVALUATE_RANKER else "第六"
    print(f"\n[{step_num}步] 初始化生成器 ({GENERATOR_MODEL})...")
    generator_kwargs = {
        "method": GENERATOR_METHOD,
        "model_name": GENERATOR_MODEL,
        "backend": GENERATOR_BACKEND,
    }

    if GENERATOR_BACKEND == "huggingface":
        generator_kwargs["torch_dtype"] = torch.float16
    elif GENERATOR_BACKEND == "vllm":
        generator_kwargs["dtype"] = "float16"
        generator_kwargs["max_model_len"] = MAX_MODEL_LEN
        generator_kwargs["gpu_memory_utilization"] = GPU_MEMORY_UTILIZATION

    generator = Generator(**generator_kwargs)

    print("  正在生成答案...")
    answers = generator.generate(reranked_documents, sampling_params=SAMPLING_PARAMS)
    print(f"  已生成 {len(answers)} 个答案")

    # ============================================================
    # 第七步：生成端评估
    # ============================================================
    step_num = "第六" if not EVALUATE_RANKER else "第七"
    if EVALUATE_METRICS:
        print(f"\n[{step_num}步] 计算生成端评估指标...")
        
        # 准备评估用的Document对象（需要包含标准答案）
        eval_documents = []
        for entry, doc in zip(process_data, reranked_documents):
            # 创建包含标准答案的Document对象
            eval_doc = Document(
                question=doc.question,
                answers=Answer([entry.get("answer", "")]),  # 使用原始数据中的answer作为标准答案
                contexts=doc.contexts[:TOP_K]  # 使用top-k上下文
            )
            eval_documents.append(eval_doc)

        # 初始化评估器
        metrics = Metrics(eval_documents)
        
        # 计算生成指标
        evaluation_results = metrics.calculate_generation_metrics(answers)
        
        print("  生成端评估结果:")
        for metric, score in evaluation_results.items():
            print(f"    {metric}: {score:.2f}%")

        # 如果需要保存每个样本的详细评分
        if SAVE_INDIVIDUAL_SCORES:
            print("  计算每个样本的详细评分...")
            
            # 计算每个样本的精确匹配分数
            data_obj = type("Data", (object,), {
                "documents": eval_documents, 
                "predictions": answers
            })()
            
            from rankify.metrics.metrics import ExactMatch, F1Score, ContainsMatch
            
            # 计算每个样本的分数
            em_metric = ExactMatch({"dataset_name": "QA_Evaluation"})
            _, individual_em = em_metric.calculate_metric(data_obj)
            
            f1_metric = F1Score({"dataset_name": "QA_Evaluation"})
            _, individual_f1 = f1_metric.calculate_metric(data_obj)
            
            contains_metric = ContainsMatch({"dataset_name": "QA_Evaluation"})
            _, individual_contains = contains_metric.calculate_metric(data_obj)
            
            # 将个体评分保存到每个条目中
            for i, entry in enumerate(process_data):
                entry["evaluation_scores"] = {
                    "exact_match": float(individual_em[i]) * 100,
                    "f1_score": float(individual_f1[i]) * 100,
                    "contains_match": float(individual_contains[i]) * 100
                }
        
        # 保存总体评估结果
        overall_evaluation = {
            "total_samples": len(process_data),
            "evaluation_metrics": evaluation_results,
            "timestamp": "2026-06-16T10:24:56+08:00"
        }
        
        # 保存评估摘要到单独文件
        eval_summary_file = OUTPUT_FILE.replace(".jsonl", "_eval_summary.json")
        with open(eval_summary_file, "w", encoding="utf-8") as f:
            json.dump(overall_evaluation, f, ensure_ascii=False, indent=2)
        print(f"  评估摘要已保存到: {eval_summary_file}")

    # ============================================================
    # 第八步：保存结果
    # ============================================================
    step_num = "第七" if EVALUATE_METRICS and not EVALUATE_RANKER else "第八"
    if EVALUATE_METRICS and EVALUATE_RANKER:
        step_num = "第八"
    
    print(f"\n[{step_num}步] 保存结果到 {OUTPUT_FILE}...")
    for entry, answer in zip(process_data, answers):
        # 追加生成的答案
        entry["generated_answer"] = answer

    save_jsonl(process_data, OUTPUT_FILE)
    print(f"  已保存 {len(process_data)} 条数据到 {OUTPUT_FILE}")

    # ============================================================
    # 结果展示
    # ============================================================
    print("\n" + "=" * 60)
    print("流水线执行完毕！")
    print("=" * 60)
    
    # 如果有ranker评估结果，显示评估摘要
    if EVALUATE_RANKER:
        print("\n=== Ranker评估摘要 ===")
        print("重排序前后对比:")
        for k in TOP_K_FOR_EVAL:
            key = f"top_{k}"
            before = retrieval_before.get(key, 0)
            after = retrieval_after.get(key, 0)
            improvement = after - before
            print(f"  {key}: {before:.2f}% → {after:.2f}% (Δ{improvement:+.2f}%)")
        
        if ndcg_results:
            print("NDCG@k指标:")
            for metric, score in ndcg_results.items():
                print(f"  {metric}: {score:.4f}")
    
    # 如果有评估结果，显示评估摘要
    if EVALUATE_METRICS:
        print("\n=== 生成端评估摘要 ===")
        for metric, score in evaluation_results.items():
            print(f"  {metric}: {score:.2f}%")
    
    # 展示前几条示例
    for i, entry in enumerate(process_data[:3]):
        print(f"\n--- 示例 {i+1} ---")
        print(f"  问题:       {entry['question']}")
        print(f"  标准答案:   {entry.get('answer', 'N/A')}")
        print(f"  生成答案:   {entry.get('generated_answer', 'N/A')}")
        if EVALUATE_METRICS and SAVE_INDIVIDUAL_SCORES:
            scores = entry.get("evaluation_scores", {})
            print(f"  评估分数:   EM={scores.get('exact_match', 0):.1f}%, F1={scores.get('f1_score', 0):.1f}%, Contains={scores.get('contains_match', 0):.1f}%")
        print(f"  排序前3:    {[(d['rank'], d['original_id'], round(d['score'], 4)) for d in entry['ranked_docs'][:3]]}")


if __name__ == "__main__":
    main()
