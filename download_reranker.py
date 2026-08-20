"""下载 bge-reranker-base 重排模型到本地 ./models/bge-reranker-base。

用法：
    python download_reranker.py

说明：
    - 优先使用 ModelScope 镜像（国内稳定），模型ID：BAAI/bge-reranker-base
    - 若未安装 modelscope，可改用 HuggingFace：将下方 snapshot_download 替换为
      from huggingface_hub import snapshot_download
      snapshot_download(repo_id="BAAI/bge-reranker-base", local_dir=local_dir)
"""
from modelscope.hub.snapshot_download import snapshot_download

model_id = "BAAI/bge-reranker-base"
local_dir = "./models/bge-reranker-base"   # 创建在 rag-api/models/ 下

print(f"正在下载重排模型 {model_id} 到 {local_dir} ...")
snapshot_download(model_id, local_dir=local_dir)
print("下载完成！rag_engine.py 的 RERANKER_MODEL 已默认指向该路径。")
