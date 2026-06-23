#!/bin/bash
###############################################################################
# Rankify Pipeline v3 - 多GPU数据并行调度脚本
#
# 核心逻辑：
#   1. Ranking 阶段：对每个 reranker，将数据集切成 N 份（N=GPU数量），
#      每个 GPU 各自起同一个 ranker 进程处理自己的数据分片，全部完成后合并
#   2. Generation 阶段：所有 ranking 完成后，将 reranker×generator 组合
#      按顺序提交到空闲 GPU 并行执行
#   3. 汇总阶段：所有 generation 完成后汇总结果
#
# 用法：
#   bash run_pipeline_v3.sh
#
# 修改下面的配置区域来适配你的环境
###############################################################################

# 确保必要的目录存在
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="/cfs_cloud_code/jiangkailin/Setwise/ranker_output/baseline_ranker_all"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# ============================================================
# ========== 配置区域（按需修改） =============================
# ============================================================

# GPU 数量和 ID 列表
NUM_GPUS=4
GPU_IDS=(0 1 2 3)

# 脚本路径（使用当前目录下的 python 脚本）
PYTHON_SCRIPT="${SCRIPT_DIR}/run_jsonl_pipeline_v3.py"


# 数据路径
INPUT_FILE="/cfs_cloud_code/jiangkailin/Setwise/processed_data/short_closed/rankify_short_closed_1000case.jsonl"
NUM_ENTRIES="all"   # "all" 或具体数字如 "100"

# 输出文件名
OUTPUT_FILENAME="output.jsonl"

# Conda 环境（如果需要激活）
CONDA_ENV="hf_download"

# Generator 配置
GENERATOR_METHOD="basic-rag"
GENERATOR_BACKEND="vllm"
MAX_MODEL_LEN=4096
GPU_MEMORY_UTILIZATION=0.4

# Pipeline 配置
TOP_K=5
EVALUATE_RANKER="true"       # "true" or "false"
EVALUATE_METRICS="true"      # "true" or "false"
SAVE_INDIVIDUAL_SCORES="true" # "true" or "false"
TOP_K_FOR_EVAL="1 3 5 10"
NDCG_CUTS="3 5 10"

# vLLM 采样参数
MAX_TOKENS=20
TEMPERATURE=0
TOP_P=0.9
REPETITION_PENALTY=1.3

# Reranker 列表（14个基础 ranker）
RERANKERS=(
    "bge-reranker-large"
    "rankllama"
    "rankvicuna"
    "rankzephyr"
    "rankgpt"
    "monot5"
    "rankt5"
    "rank4gen"
    "setr"
    "reasonrank-7b"
    "rearank-7b"
    "setwise-sft-7b"
    "rank1-7b"
    "rankr1-7b"
)

# Generator 列表
GENERATORS=(
    "meta-llama/Llama-3.1-8B-Instruct"
    "Qwen/Qwen3-8B"
)

# 日志目录（已在脚本开始处创建）
LOG_DIR="${OUTPUT_DIR}/logs"

# ============================================================
# ========== 工具函数 =========================================
# ============================================================

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}[INFO $(date '+%H:%M:%S')]${NC} $*"
}

log_success() {
    echo -e "${GREEN}[DONE $(date '+%H:%M:%S')]${NC} $*"
}

log_warn() {
    echo -e "${YELLOW}[WARN $(date '+%H:%M:%S')]${NC} $*"
}

log_error() {
    echo -e "${RED}[ERROR $(date '+%H:%M:%S')]${NC} $*"
}

log_phase() {
    echo -e "${CYAN}[PHASE $(date '+%H:%M:%S')]${NC} $*"
}

# GPU 状态追踪数组（用于 generation 阶段的调度）
declare -a GPU_PIDS
for i in $(seq 0 $((NUM_GPUS - 1))); do
    GPU_PIDS[$i]=0
done

# 等待某个 GPU 空闲（用于 generation 阶段）
wait_for_free_gpu() {
    FREE_GPU_IDX=-1
    while true; do
        for i in $(seq 0 $((NUM_GPUS - 1))); do
            pid=${GPU_PIDS[$i]}
            if [ "$pid" -eq 0 ]; then
                FREE_GPU_IDX=$i
                return
            fi
            if ! kill -0 "$pid" 2>/dev/null; then
                wait "$pid" 2>/dev/null
                exit_code=$?
                if [ $exit_code -ne 0 ]; then
                    log_warn "GPU ${GPU_IDS[$i]} 上的任务(PID=$pid)退出码为 $exit_code"
                fi
                GPU_PIDS[$i]=0
                FREE_GPU_IDX=$i
                return
            fi
        done
        sleep 5
    done
}

# 等待所有 GPU 上的任务完成（用于 generation 阶段）
wait_all_gpus() {
    log_info "等待所有 GPU 任务完成..."
    for i in $(seq 0 $((NUM_GPUS - 1))); do
        pid=${GPU_PIDS[$i]}
        if [ "$pid" -ne 0 ]; then
            wait "$pid" 2>/dev/null
            exit_code=$?
            if [ $exit_code -ne 0 ]; then
                log_warn "GPU ${GPU_IDS[$i]} 上的任务(PID=$pid)退出码为 $exit_code"
            fi
            GPU_PIDS[$i]=0
        fi
    done
    log_success "所有 GPU 任务完成！"
}

# ============================================================
# ========== 激活环境 =========================================
# ============================================================
if [ -n "$CONDA_ENV" ]; then
    log_info "激活 Conda 环境: $CONDA_ENV"
    if command -v conda &>/dev/null; then
        eval "$(conda shell.bash hook)"
        conda activate "$CONDA_ENV"
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda activate "$CONDA_ENV"
    fi
fi

# 设置代理（用于下载 HuggingFace 模型）
export http_proxy="http://star-proxy.oa.com:3128"
export https_proxy="http://star-proxy.oa.com:3128"

# ============================================================
# ========== 阶段 1：Ranking（数据并行分片）====================
# ============================================================
#
# 核心思路：对每个 reranker，启动 NUM_GPUS 个进程
#   - 进程 i 处理 shard_id=i, num_shards=NUM_GPUS
#   - 每个进程绑定到 GPU_IDS[i]
#   - 所有进程完成后，调用 merge-shards 合并结果
#   - 然后才进入下一个 reranker
# ============================================================

echo ""
echo "###############################################################################"
echo "#                         阶段 1: RANKING (数据并行)                           #"
echo "#  共 ${#RERANKERS[@]} 个 Reranker，每个使用 ${NUM_GPUS} 个 GPU 并行分片处理           #"
echo "###############################################################################"
echo ""

RANK_START_TIME=$(date +%s)
RANK_TASK_IDX=0
TOTAL_RANK_TASKS=${#RERANKERS[@]}

# Ensure log directory exists before starting ranking tasks
mkdir -p "${LOG_DIR}" || { echo "FATAL: Cannot create log directory ${LOG_DIR}"; exit 1; }

for reranker in "${RERANKERS[@]}"; do
    RANK_TASK_IDX=$((RANK_TASK_IDX + 1))

    # 检查是否已有合并后的缓存（跳过已完成的）
    CACHE_FILE="${OUTPUT_DIR}/${reranker}/ranker_cache.jsonl"
    if [ -f "$CACHE_FILE" ]; then
        log_info "[${RANK_TASK_IDX}/${TOTAL_RANK_TASKS}] ${reranker}: 缓存已存在，跳过"
        continue
    fi

    log_phase "[${RANK_TASK_IDX}/${TOTAL_RANK_TASKS}] 开始 ${reranker} 数据并行排序 (${NUM_GPUS} 个分片)"

    RERANKER_START=$(date +%s)

    # ---- 启动 N 个分片进程，每个 GPU 一个 ----
    declare -a SHARD_PIDS
    SHARD_FAILED=0

    for shard_id in $(seq 0 $((NUM_GPUS - 1))); do
        GPU_ID=${GPU_IDS[$shard_id]}
        LOG_FILE="${LOG_DIR}/rank_${reranker}_shard${shard_id}.log"

        # 检查该分片是否已完成
        SHARD_FILE="${OUTPUT_DIR}/${reranker}/ranker_cache_shard_${shard_id}.jsonl"
        if [ -f "$SHARD_FILE" ]; then
            log_info "  分片 ${shard_id}: 已存在，跳过"
            SHARD_PIDS[$shard_id]=0
            continue
        fi

        RANK_CMD=(python "${PYTHON_SCRIPT}" rank
            --reranker "$reranker"
            --gpu "$GPU_ID"
            --input "$INPUT_FILE"
            --output-dir "$OUTPUT_DIR"
            --num-entries "$NUM_ENTRIES"
            --top-k "$TOP_K"
            --top-k-for-eval $TOP_K_FOR_EVAL
            --ndcg-cuts $NDCG_CUTS
            --shard-id "$shard_id"
            --num-shards "$NUM_GPUS"
            --no-evaluate-ranker
        )

        CUDA_VISIBLE_DEVICES="$GPU_ID" "${RANK_CMD[@]}" > "$LOG_FILE" 2>&1 &
        SHARD_PIDS[$shard_id]=$!
        log_info "  分片 ${shard_id} -> GPU ${GPU_ID} (PID=${SHARD_PIDS[$shard_id]})"
    done

    # ---- 等待所有分片完成 ----
    log_info "  等待 ${reranker} 的所有分片完成..."
    for shard_id in $(seq 0 $((NUM_GPUS - 1))); do
        pid=${SHARD_PIDS[$shard_id]}
        if [ "$pid" -ne 0 ]; then
            wait "$pid" 2>/dev/null
            exit_code=$?
            if [ $exit_code -ne 0 ]; then
                log_error "  分片 ${shard_id} 失败 (退出码=$exit_code)，查看日志: ${LOG_DIR}/rank_${reranker}_shard${shard_id}.log"
                SHARD_FAILED=1
            fi
        fi
    done
    unset SHARD_PIDS

    if [ "$SHARD_FAILED" -eq 1 ]; then
        log_error "  ${reranker} 有分片失败，跳过合并，请检查日志"
        continue
    fi

    # ---- 合并分片 ----
    log_info "  合并 ${NUM_GPUS} 个分片..."
    MERGE_LOG="${LOG_DIR}/rank_${reranker}_merge.log"
    MERGE_CMD=(python "${PYTHON_SCRIPT}" merge-shards
        --reranker "$reranker"
        --output-dir "$OUTPUT_DIR"
        --num-shards "$NUM_GPUS"
        --input "$INPUT_FILE"
        --num-entries "$NUM_ENTRIES"
        --top-k "$TOP_K"
        --top-k-for-eval $TOP_K_FOR_EVAL
        --ndcg-cuts $NDCG_CUTS
    )
    if [ "$EVALUATE_RANKER" = "true" ]; then
        MERGE_CMD+=(--evaluate-ranker)
    else
        MERGE_CMD+=(--no-evaluate-ranker)
    fi
    "${MERGE_CMD[@]}" > "$MERGE_LOG" 2>&1
    merge_exit=$?

    RERANKER_END=$(date +%s)
    RERANKER_ELAPSED=$((RERANKER_END - RERANKER_START))

    if [ $merge_exit -eq 0 ]; then
        log_success "  ${reranker} 完成！耗时: $((RERANKER_ELAPSED / 60))分$((RERANKER_ELAPSED % 60))秒"
    else
        log_error "  ${reranker} 合并失败 (退出码=$merge_exit)，查看日志: $MERGE_LOG"
    fi
done

RANK_END_TIME=$(date +%s)
RANK_ELAPSED=$((RANK_END_TIME - RANK_START_TIME))
log_success "Ranking 阶段完成！总耗时: $((RANK_ELAPSED / 60))分$((RANK_ELAPSED % 60))秒"

# ============================================================
# ========== 阶段 2：Generation ================================
# ============================================================
#
# Generation 阶段使用传统的 GPU 池调度：
#   每个 reranker×generator 组合是一个任务
#   哪个 GPU 空闲就提交下一个任务
# ============================================================

echo ""
echo "###############################################################################"
echo "#                       阶段 2: GENERATION                                     #"
echo "#  共 $((${#RERANKERS[@]} * ${#GENERATORS[@]})) 个组合，使用 ${NUM_GPUS} 个 GPU 并行调度                     #"
echo "###############################################################################"
echo ""

GEN_START_TIME=$(date +%s)
GEN_TASK_IDX=0
TOTAL_GEN_TASKS=$((${#RERANKERS[@]} * ${#GENERATORS[@]}))

# 重置 GPU 状态
for i in $(seq 0 $((NUM_GPUS - 1))); do
    GPU_PIDS[$i]=0
done

for reranker in "${RERANKERS[@]}"; do
    for generator in "${GENERATORS[@]}"; do
        GEN_TASK_IDX=$((GEN_TASK_IDX + 1))

        # 检查是否已完成
        GEN_DIR_NAME="${generator//\//_}"
        OUTPUT_FILE="${OUTPUT_DIR}/${reranker}/${GEN_DIR_NAME}/${OUTPUT_FILENAME}"
        if [ -f "$OUTPUT_FILE" ]; then
            log_info "[${GEN_TASK_IDX}/${TOTAL_GEN_TASKS}] ${reranker}+${generator##*/}: 输出已存在，跳过"
            continue
        fi

        # 检查 ranker cache 是否存在
        CACHE_FILE="${OUTPUT_DIR}/${reranker}/ranker_cache.jsonl"
        if [ ! -f "$CACHE_FILE" ]; then
            log_warn "[${GEN_TASK_IDX}/${TOTAL_GEN_TASKS}] ${reranker}: 缓存不存在，跳过 generation"
            continue
        fi

        # 等待空闲 GPU
        wait_for_free_gpu
        GPU_IDX=$FREE_GPU_IDX
        GPU_ID=${GPU_IDS[$GPU_IDX]}

        log_info "[${GEN_TASK_IDX}/${TOTAL_GEN_TASKS}] 提交 ${reranker}+${generator##*/} -> GPU ${GPU_ID}"

        # 后台运行 generation 任务
        GEN_SHORT_NAME="${generator##*/}"
        LOG_FILE="${LOG_DIR}/gen_${reranker}_${GEN_SHORT_NAME}.log"
        GEN_CMD=(python "${PYTHON_SCRIPT}" generate
            --reranker "$reranker"
            --generator "$generator"
            --gpu "$GPU_ID"
            --input "$INPUT_FILE"
            --output-dir "$OUTPUT_DIR"
            --num-entries "$NUM_ENTRIES"
            --generator-method "$GENERATOR_METHOD"
            --generator-backend "$GENERATOR_BACKEND"
            --max-model-len "$MAX_MODEL_LEN"
            --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
            --top-k "$TOP_K"
            --max-tokens "$MAX_TOKENS"
            --temperature "$TEMPERATURE"
            --top-p "$TOP_P"
            --repetition-penalty "$REPETITION_PENALTY"
        )
        if [ "$EVALUATE_METRICS" = "true" ]; then
            GEN_CMD+=(--evaluate-metrics)
        else
            GEN_CMD+=(--no-evaluate-metrics)
        fi
        if [ "$SAVE_INDIVIDUAL_SCORES" = "true" ]; then
            GEN_CMD+=(--save-individual-scores)
        else
            GEN_CMD+=(--no-save-individual-scores)
        fi
        CUDA_VISIBLE_DEVICES="$GPU_ID" "${GEN_CMD[@]}" > "$LOG_FILE" 2>&1 &

        GPU_PIDS[$GPU_IDX]=$!
        log_info "  PID=${GPU_PIDS[$GPU_IDX]}, 日志: $LOG_FILE"
    done
done

# 等待所有 generation 任务完成
wait_all_gpus

GEN_END_TIME=$(date +%s)
GEN_ELAPSED=$((GEN_END_TIME - GEN_START_TIME))
log_success "Generation 阶段完成！总耗时: $((GEN_ELAPSED / 60))分$((GEN_ELAPSED % 60))秒"

# ============================================================
# ========== 阶段 3：汇总 ======================================
# ============================================================
echo ""
echo "###############################################################################"
echo "#                         阶段 3: SUMMARIZE                                    #"
echo "###############################################################################"
echo ""

python "${PYTHON_SCRIPT}" summarize \
    --input "$INPUT_FILE" \
    --output-dir "$OUTPUT_DIR" \
    --num-entries "$NUM_ENTRIES" \
    --rerankers "${RERANKERS[@]}" \
    --generators "${GENERATORS[@]}"

# ============================================================
# ========== 完成 ==============================================
# ============================================================
TOTAL_END_TIME=$(date +%s)
TOTAL_ELAPSED=$((TOTAL_END_TIME - RANK_START_TIME))

echo ""
echo "###############################################################################"
echo "#                         全部完成！                                            #"
echo "###############################################################################"
echo ""
echo "  Ranking 耗时:     $((RANK_ELAPSED / 60))分$((RANK_ELAPSED % 60))秒"
echo "  Generation 耗时:  $((GEN_ELAPSED / 60))分$((GEN_ELAPSED % 60))秒"
echo "  总耗时:           $((TOTAL_ELAPSED / 60))分$((TOTAL_ELAPSED % 60))秒"
echo ""
echo "  输出目录:  ${OUTPUT_DIR}"
echo "  汇总文件:  ${OUTPUT_DIR}/all_rankers_summary.jsonl"
echo "  日志目录:  ${LOG_DIR}"
echo ""
