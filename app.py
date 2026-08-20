import os
import shutil
from typing import Annotated, List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
import rag_engine
from rag_engine import build_index_from_files, answer_question

app = FastAPI(title="文档问答 API", version="1.0")

# --- OpenAPI 兼容补丁：FastAPI 0.141 默认生成 OpenAPI 3.1，上传字段用
# contentMediaType，但 Swagger UI 只认 3.0 的 format:binary，故把
# multipart/form-data 里的上传字段降级到 3.0 语法，Swagger UI 才能渲染文件选择器。
# 注意：FastAPI 把 body schema 放到 components/schemas 下并通过 $ref 引用，
# 所以 patch 需要递归遍历整个 schema。
def _normalize_property_for_file_upload(prop_schema: dict) -> None:
    if not isinstance(prop_schema, dict):
        return
    if prop_schema.get("contentMediaType"):
        prop_schema["type"] = "string"
        prop_schema["format"] = "binary"
        prop_schema.pop("contentMediaType", None)
        return
    if prop_schema.get("type") == "array":
        items = prop_schema.get("items")
        if isinstance(items, dict) and items.get("contentMediaType"):
            items["type"] = "string"
            items["format"] = "binary"
            items.pop("contentMediaType", None)


def _patch_upload_fields_to_openapi_30(openapi_schema: dict) -> dict:
    def walk(node):
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        # multipart 字段处理（也覆盖普通 object 的 properties）
        for prop_schema in node.get("properties", {}).values():
            _normalize_property_for_file_upload(prop_schema)
        # 递归容器
        for v in node.values():
            walk(v)

    walk(openapi_schema)
    return openapi_schema


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version=app.version, routes=app.routes,
                          openapi_version="3.0.3")
    app.openapi_schema = _patch_upload_fields_to_openapi_30(schema)
    return app.openapi_schema


app.openapi = custom_openapi

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[str] = []

class UploadResponse(BaseModel):
    status: str
    message: str
    file_count: int

@app.get("/")
def root():
    return {"message": "文档问答 API 已启动，请访问 /docs 查看交互文档"}

@app.post("/upload", response_model=UploadResponse)
async def upload_files(
    files: Annotated[List[UploadFile], File(description="支持 PDF / TXT / MD，可多选")]
):
    saved_paths = []
    for file in files:
        file_path = os.path.join(rag_engine.UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_paths.append(file_path)

    try:
        new_vectorstore = build_index_from_files(saved_paths)
        rag_engine.vectorstore = new_vectorstore
        return UploadResponse(
            status="success",
            message=f"成功上传 {len(files)} 个文件并构建索引。",
            file_count=len(files)
        )
    except Exception as e:
        for path in saved_paths:
            if os.path.exists(path):
                os.remove(path)
        raise HTTPException(status_code=500, detail=f"索引构建失败: {str(e)}")

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if rag_engine.vectorstore is None:
        raise HTTPException(status_code=404, detail="向量索引不存在，请先上传文档。")
    try:
        result = answer_question(request.question, rag_engine.vectorstore)
        return QueryResponse(answer=result["answer"], sources=result["sources"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答失败: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)