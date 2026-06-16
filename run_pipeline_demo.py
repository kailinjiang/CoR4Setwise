"""
Rankify 完整 Pipeline 演示脚本（Rank4Gen 版本）
- 数据集: bamboogle-test（最小数据集，约125条问题）
- Retriever: BM25
- Reranker: Rank4Gen (Setwise LLM-based ranking)
- Generator: 本地开源模型 (vLLM backend)

所有模型和数据集会自动下载到: /cfs_cloud_code/jiangkailin/Rankify_model_data

使用前需要先启动 Rank4Gen vLLM 服务：
    python -m vllm.entrypoints.openai.api_server \
        --model Rank4Gen-DPO-Qwen3-8B \
        --port 8000 \
        --dtype float16 \
        --max-model-len 40960
"""

import torch
from rankify.dataset.dataset import Dataset, Document
from rankify.generator.generator import Generator
from rankify.models.reranking import Reranking

# ============================================================
# 配置
# ============================================================

# 数据集配置（bamboogle-test 是最小的数据集）
RETRIEVER_NAME = "bm25"
DATASET_NAME = "bamboogle-test"

# Reranker 配置 - Rank4Gen (Setwise 范式)
RERANKER_METHOD = "rank4gen"
RERANKER_MODEL = "Rank4Gen-DPO-Qwen3-8B"

# Rank4Gen 专用配置
RANK4GEN_API_BASE = "http://localhost:8000/v1"  # vLLM 服务地址
RANK4GEN_DOWNSTREAM_MODEL = "Qwen2.5-7B-Instruct"  # 下游生成器名，用于偏好对齐
RANK4GEN_LANG = "en"        # prompt 语言: "en" 或 "zh"
RANK4GEN_MODE = "index"     # 输出模式: "index" 或 "snapshot"
RANK4GEN_TOP_K = 5          # 最多保留多少个文档 (0=模型自主决定)

# Generator 配置（选一个你机器能跑的开源模型）
# 按模型大小从小到大排列，根据你的 GPU 显存选择：
#   - "meta-llama/Llama-3.2-1B-Instruct"   (~2GB 显存)
#   - "meta-llama/Llama-3.2-3B-Instruct"   (~6GB 显存)
#   - "Qwen/Qwen2.5-7B-Instruct"           (~14GB 显存)
#   - "meta-llama/Meta-Llama-3.1-8B-Instruct" (~16GB 显存)
GENERATOR_METHOD = "basic-rag"
GENERATOR_MODEL = "Qwen/Qwen2.5-7B-Instruct"
GENERATOR_BACKEND = "vllm"  # "huggingface" 或 "vllm"（vllm 更快）


def main():
    print("=" * 60)
    print("Rankify Pipeline 全流程演示")
    print("=" * 60)

    # ============================================================
    # Step 1: 加载数据集
    # ============================================================
    print("\n[Step 1] 加载数据集...")
    print(f"  Retriever: {RETRIEVER_NAME}")
    print(f"  Dataset:   {DATASET_NAME}")

    dataset = Dataset(
        retriever=RETRIEVER_NAME,
        dataset_name=DATASET_NAME,
        n_docs=10  # 每个 query 使用 10 个检索文档
    )
    documents = dataset.download(force_download=False)  # 下载并加载数据集

    print(f"  加载完成！共 {len(documents)} 条数据")
    print(f"  示例问题: {documents[0].question}")

    # ============================================================
    # Step 2: Reranking（使用 Rank4Gen Setwise 排序）
    # ============================================================
    print("\n[Step 2] 初始化 Rank4Gen Reranker...")
    print(f"  Method: {RERANKER_METHOD}")
    print(f"  Model:  {RERANKER_MODEL}")
    print(f"  API Base: {RANK4GEN_API_BASE}")
    print(f"  Downstream Model: {RANK4GEN_DOWNSTREAM_MODEL}")
    print(f"  Language: {RANK4GEN_LANG}, Mode: {RANK4GEN_MODE}")

    reranker = Reranking(
        method=RERANKER_METHOD,
        model_name=RERANKER_MODEL,
        api_base=RANK4GEN_API_BASE,
        downstream_model=RANK4GEN_DOWNSTREAM_MODEL,
        lang=RANK4GEN_LANG,
        mode=RANK4GEN_MODE,
        top_k=RANK4GEN_TOP_K,
    )

    print("  对文档进行 Rank4Gen Setwise 重排序...")
    # 只取前 5 条数据做演示
    demo_docs = documents[:5]
    reranked_documents = reranker.rank(demo_docs)

    print(f"  重排序完成！处理了 {len(reranked_documents)} 条数据")

    # ============================================================
    # Step 3: 生成答案（使用本地开源模型）
    # ============================================================
    print("\n[Step 3] 初始化 Generator...")
    print(f"  Method:  {GENERATOR_METHOD}")
    print(f"  Model:   {GENERATOR_MODEL}")
    print(f"  Backend: {GENERATOR_BACKEND}")

    generator_kwargs = {
        "method": GENERATOR_METHOD,
        "model_name": GENERATOR_MODEL,
        "backend": GENERATOR_BACKEND,
    }

    if GENERATOR_BACKEND == "huggingface":
        generator_kwargs["torch_dtype"] = torch.float16
    elif GENERATOR_BACKEND == "vllm":
        generator_kwargs["dtype"] = "float16"
        generator_kwargs["max_model_len"] = 4096

    generator = Generator(**generator_kwargs)

    print("  生成答案中...")
    answers = generator.generate(reranked_documents)

    # ============================================================
    # Step 4: 输出结果
    # ============================================================
    print("\n" + "=" * 60)
    print("结果展示")
    print("=" * 60)

    for i, (doc, answer) in enumerate(zip(reranked_documents, answers)):
        print(f"\n--- Q{i+1} ---")
        print(f"  问题: {doc.question}")
        print(f"  生成答案: {answer}")
        if doc.answers:
            print(f"  参考答案: {doc.answers}")
        print()

    print("=" * 60)
    print("Pipeline 全流程完成!")
    print(f"模型和数据缓存位置: /cfs_cloud_code/jiangkailin/Rankify_model_data")
    print(f"Reranker: Rank4Gen (Setwise, downstream={RANK4GEN_DOWNSTREAM_MODEL})")
    print("=" * 60)


if __name__ == "__main__":
    main()
