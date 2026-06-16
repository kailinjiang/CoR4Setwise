"""
使用 ModelScope 下载 Rank4Gen 和 SetR 模型权重
"""
from modelscope import snapshot_download
import os

# 下载目录
DOWNLOAD_DIR = "/cfs_cloud_code/jiangkailin/Rankify_model_data/modelscope"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# 下载 Rank4Gen-DPO-Qwen3-8B
print("=" * 60)
print("正在下载 JohnnyFan/Rank4Gen-DPO-Qwen3-8B ...")
print("=" * 60)
rank4gen_path = snapshot_download(
    "JohnnyFan/Rank4Gen-DPO-Qwen3-8B",
    cache_dir=DOWNLOAD_DIR,
)
print(f"Rank4Gen 下载完成: {rank4gen_path}")

# 下载 SETR-Qwen3-8B
print("=" * 60)
print("正在下载 JohnnyFan/SETR-Qwen3-8B ...")
print("=" * 60)
setr_path = snapshot_download(
    "JohnnyFan/SETR-Qwen3-8B",
    cache_dir=DOWNLOAD_DIR,
)
print(f"SetR 下载完成: {setr_path}")

print("\n" + "=" * 60)
print("所有模型下载完成！")
print(f"  Rank4Gen: {rank4gen_path}")
print(f"  SetR:     {setr_path}")
print("=" * 60)
