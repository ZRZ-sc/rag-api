import os
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

load_dotenv()
llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    timeout=10   # 设置 10 秒超时
)
try:
    print(llm.invoke("你好"))
except Exception as e:
    print("调用失败:", e)