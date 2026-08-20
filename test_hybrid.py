"""本地验证混合检索 + 重排链路（默认使用 Milvus Lite，零运维，无需 Docker）。

步骤：
    1. 拉取模型：python download_model.py && python download_reranker.py
       （已下载则可跳过；Windows 默认走嵌入式 Milvus Lite，自动在进程内启动）
    2. 运行本脚本：python test_hybrid.py

若改用外部 Milvus（Docker Standalone / Zilliz Cloud），设置环境变量：
    set MILVUS_URI=http://localhost:19530
并先 docker compose up -d 拉起服务。

本脚本不依赖 HTTP 服务，直接调用 rag_engine 的核心函数，便于排查检索质量。
"""
import json
import rag_engine
from rag_engine import build_index_from_files, answer_question

# 1. 用测试文档构建索引（稠密写入 Milvus，文本落盘供 BM25 使用）
print(">>> 构建索引 ...")
vs = build_index_from_files(["test.txt"])
print(">>> 索引构建完成。\n")

# 2. 读取待问问题
with open("query.json", "r", encoding="utf-8") as f:
    question = json.load(f)["question"]
print(f">>> 问题：{question}\n")

# 3. 混合检索 + 重排 + 生成
result = answer_question(question, vs)

print("\n>>> 最终答案：")
print(result["answer"])

print("\n>>> 引用的上下文片段（重排后 Top-N）：")
for i, src in enumerate(result["sources"], 1):
    print(f"[{i}] {src}")
