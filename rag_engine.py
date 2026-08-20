import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
from dotenv import load_dotenv

# ---------- 加载 .env（显式指定路径，兼容 gunicorn/uvicorn 启动目录不同的情况）----------
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True, verbose=True)

# HuggingFace 镜像（任何网络请求前生效）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# ---------- 其余导入 ----------
import shutil
import pickle
from typing import List, Optional

from langchain_community.document_loaders import TextLoader, PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

# ---------- 混合检索 + 重排相关 ----------
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# ===================== 配置区 =====================
EMBEDDING_MODEL = "./models/bge-small-zh-v1.5"     # 本地稠密向量模型（512维）
RERANKER_MODEL = "./models/bge-reranker-base"       # 本地交叉编码器重排模型

# Milvus 连接：
#  - 默认使用 Milvus Lite（本地单文件，零运维，Windows 同样可用）：uri 指向一个 .db 文件，
#    引擎会在进程内启动由 milvus-lite 提供的嵌入式 gRPC 服务，无需 Docker。
#  - 若把 MILVUS_URI 设为 http(s):// 地址，则改为连接外部 Milvus
#    （Docker Standalone / Zilliz Cloud），此时需自行保证服务已启动。
MILVUS_URI = os.getenv("MILVUS_URI", "./milvus_lite.db")
COLLECTION_NAME = "rag_docs"

UPLOAD_DIR = "./uploads"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

RETRIEVE_K = 10        # 每个子检索器召回的候选数量（融合前）
RERANK_TOP_N = 3       # 重排后最终送入 LLM 的片段数
USE_RERANKER = True    # 关闭后跳过重排，仅做混合召回

# 稀疏/稠密融合权重（加权 RRF 中乘入各检索器排名得分，权重越高话语权越大）
DENSE_WEIGHT = 0.6
SPARSE_WEIGHT = 0.4
RRF_C = 60             # Reciprocal Rank Fusion 常数

# BM25 词表持久化路径（Milvus 只存向量，BM25 需要原始文本，单独落盘以便重启重建）。
# 放在 UPLOAD_DIR 内，使其随 uploads 卷持久化；容器重建后仍能做完整混合检索。
CHUNKS_STORE = os.path.join(UPLOAD_DIR, ".chunks_store.pkl")

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------- Milvus 连接解析（Lite / 外部 自动切换）----------
def resolve_milvus_uri() -> str:
    """将配置中的 MILVUS_URI 解析为 pymilvus 可连接的地址。

    - 以 http(s):// 开头：视为外部 Milvus，原样返回（服务需自行启动）。
    - 否则视为本地 .db 路径：启动 milvus-lite 嵌入式服务并返回其 http 地址。
    """
    uri = MILVUS_URI
    if uri.startswith("http://") or uri.startswith("https://"):
        return uri
    try:
        from milvus_lite import server_manager_instance
        started = server_manager_instance.start_and_get_uri(uri)
        if started:
            return started
        print("milvus-lite 嵌入式服务启动失败，将尝试直接以文件 uri 连接（可能不可用）。")
    except Exception as e:
        print(f"milvus-lite 启动异常: {e}")
    return uri

# ---------- 初始化模型 ----------
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("未找到 DEEPSEEK_API_KEY，请在 .env 文件中设置。")

llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.3,
    api_key=api_key,
    timeout=60,
    max_retries=1,
    request_timeout=30
)

# 重排器懒加载（首次调用时才占显存/内存）
_reranker = None
def get_reranker() -> Optional[CrossEncoderReranker]:
    global _reranker
    if _reranker is None and USE_RERANKER:
        try:
            cross_encoder = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
            _reranker = CrossEncoderReranker(model=cross_encoder, top_n=RERANK_TOP_N)
        except Exception as e:
            print(f"重排模型加载失败，将跳过重排: {e}")
            _reranker = False  # 标记为失败，避免反复尝试
    return _reranker if _reranker else None

# ---------- 全局状态 ----------
vectorstore: Optional[Milvus] = None
_bm25: Optional[BM25Retriever] = None


# ===================== 文档加载与切分 =====================
def load_document(file_path: str) -> List[Document]:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    elif ext == ".pdf":
        loader = PDFPlumberLoader(file_path)
    else:
        raise ValueError(f"不支持的文件类型: {ext}")
    return loader.load()


def split_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def _save_chunks(chunks: List[Document]) -> None:
    with open(CHUNKS_STORE, "wb") as f:
        pickle.dump([(d.page_content, d.metadata) for d in chunks], f)


def _load_chunks() -> List[Document]:
    if not os.path.exists(CHUNKS_STORE):
        return []
    try:
        with open(CHUNKS_STORE, "rb") as f:
            data = pickle.load(f)
        return [Document(page_content=c, metadata=m) for c, m in data]
    except Exception:
        return []


# ===================== 索引构建 / 加载 =====================
def build_index_from_files(file_paths: List[str]) -> Milvus:
    global vectorstore, _bm25
    all_docs: List[Document] = []
    for path in file_paths:
        all_docs.extend(load_document(path))
    chunks = split_documents(all_docs)

    vs = Milvus.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        connection_args={"uri": resolve_milvus_uri()},
        drop_old=True,                       # 重建时清空旧集合
        index_params={"metric_type": "COSINE", "index_type": "AUTOINDEX", "params": {}},
        consistency_level="Eventually",
        enable_dynamic_field=True,
    )
    _save_chunks(chunks)
    _bm25 = None                            # 失效缓存，下次检索重建
    vectorstore = vs
    return vs


def load_existing_index() -> Optional[Milvus]:
    try:
        vs = Milvus(
            embedding_function=embedding_model,
            collection_name=COLLECTION_NAME,
            connection_args={"uri": resolve_milvus_uri()},
            consistency_level="Eventually",
            enable_dynamic_field=True,
        )
        # 仅当集合真实存在时才认为索引可用
        if vs.client.has_collection(COLLECTION_NAME):
            return vs
        return None
    except Exception as e:
        print(f"加载 Milvus 索引失败（可能尚未构建或 Milvus 未启动）: {e}")
        return None


# ===================== 检索流水线：稠密 + 稀疏 + 重排 =====================
def build_hybrid_retriever(vs: Milvus):
    """构造 混合检索器：Milvus 稠密向量 + BM25 稀疏词频，RRF 融合，再接交叉编码器重排。"""
    global _bm25
    dense_retriever = vs.as_retriever(search_kwargs={"k": RETRIEVE_K})

    chunks = _load_chunks()
    if chunks:
        if _bm25 is None:
            _bm25 = BM25Retriever.from_documents(chunks)
            _bm25.k = RETRIEVE_K
        sparse_retriever = _bm25
        # 该版本 EnsembleRetriever 固定使用加权 RRF（reciprocal rank fusion），
        # 权重会乘入每个检索器的排名得分，因此 DENSE_WEIGHT/SPARSE_WEIGHT 生效。
        hybrid = EnsembleRetriever(
            retrievers=[dense_retriever, sparse_retriever],
            weights=[DENSE_WEIGHT, SPARSE_WEIGHT],
            c=RRF_C,
        )
    else:
        # 无 BM25 词表时退化为纯稠密检索
        hybrid = dense_retriever

    reranker = get_reranker()
    if reranker:
        return ContextualCompressionRetriever(
            base_compressor=reranker,
            base_retriever=hybrid,
        )
    return hybrid


# ===================== 问答 =====================
PROMPT_TEMPLATE = """你是一个专业的文档问答助手。请根据以下上下文回答用户的问题。
如果无法从上下文中找到答案，请直接说"根据现有文档无法回答该问题"，不要编造信息。

上下文：
{context}

问题：{question}
回答："""


def answer_question(question: str, vs: Optional[Milvus] = None) -> dict:
    target = vs or vectorstore
    if target is None:
        raise ValueError("向量索引不存在，请先上传文档。")

    retriever = build_hybrid_retriever(target)
    docs = retriever.invoke(question)
    print(f"检索+重排后共 {len(docs)} 个片段：")
    for i, doc in enumerate(docs):
        print(f"片段 {i+1} 长度: {len(doc.page_content)} 字符")

    def format_docs(d):
        return "\n\n".join(x.page_content for x in d)

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = (
        {"context": lambda _: format_docs(docs), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    answer = chain.invoke(question)
    return {"answer": answer, "sources": [d.page_content for d in docs]}


# ===================== 启动加载 =====================
vectorstore = load_existing_index()
if vectorstore is None:
    print("未找到已有索引，请先上传文档构建索引（需先启动 Milvus）。")
else:
    print("已加载 Milvus 索引。")
