import requests
try:
    with open("test.txt", "rb") as f:
        resp = requests.post("http://localhost:8000/upload", files={"files": f}, timeout=30)
    print("状态码:", resp.status_code)
    print("响应:", resp.json())
except Exception as e:
    print("请求失败:", e)