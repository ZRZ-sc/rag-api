from modelscope.hub.snapshot_download import snapshot_download

# 指定模型ID和本地保存路径（相对于当前目录）
model_id = "BAAI/bge-small-zh-v1.5"
local_dir = "./models/bge-small-zh-v1.5"   # 会创建在 rag-api/models/ 下

print(f"正在下载模型 {model_id} 到 {local_dir} ...")
snapshot_download(model_id, local_dir=local_dir)
print("下载完成！")