import streamlit as st
import requests
import os
import json

# 页面配置
st.set_page_config(page_title="赢时胜估值对账差错排查知识库", page_icon="📊")
st.title("📊 赢时胜估值对账差错排查知识库")

# ollama 本地服务地址
OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "qwen:7b"

# 加载本地对账文档
def load_docs(data_dir="./data"):
    docs = []
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        return docs
    for file in os.listdir(data_dir):
        file_path = os.path.join(data_dir, file)
        if file.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                docs.append(f.read())
    return docs

# 调用 ollama 原生嵌入 API
def get_embedding(text):
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "input": text},
        timeout=30
    )
    response.raise_for_status()
    return response.json()["embedding"]

# 余弦相似度计算（检索用）
def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x ** 2 for x in a) ** 0.5
    norm_b = sum(x ** 2 for x in b) ** 0.5
    return dot_product / (norm_a * norm_b) if norm_a * norm_b != 0 else 0

# 初始化知识库（缓存）
@st.cache_resource(show_spinner="正在加载对账知识库...")
def init_knowledge_base():
    raw_docs = load_docs()
    if not raw_docs:
        st.warning("⚠️ data 文件夹暂无对账资料，请上传 .txt 格式文档后再提问！")
        return [], []
    
    # 中文分块（简单分块，无 langchain 依赖）
    chunks = []
    for doc in raw_docs:
        # 按句号分块，每块最大 500 字
        sentences = doc.split("。")
        current_chunk = ""
        for sent in sentences:
            if len(current_chunk) + len(sent) < 500:
                current_chunk += sent + "。"
            else:
                chunks.append(current_chunk)
                current_chunk = sent + "。"
        if current_chunk:
            chunks.append(current_chunk)
    
    # 计算每个块的嵌入向量
    embeddings = []
    for chunk in chunks:
        emb = get_embedding(chunk)
        embeddings.append(emb)
    
    return chunks, embeddings

# 调用 ollama 原生大模型 API
def generate_answer(context, question):
    prompt = f"""
你是赢时胜估值系统资管托管对账专家，严格基于以下知识库回答，禁止编造内容。
回答必须包含：1.业务类型 2.差异指标 3.可能原因 4.排查步骤，专业严谨。

知识库：{context}
用户问题：{question}
回答：
"""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={"model": LLM_MODEL, "prompt": prompt, "stream": False},
        timeout=60
    )
    response.raise_for_status()
    return response.json()["response"]

# 初始化知识库
chunks, embeddings = init_knowledge_base()
if not chunks:
    st.stop()

# 对话界面
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "你好，我是赢时胜估值对账专家，有什么可以帮你？"}]

# 显示历史对话
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# 用户提问
if prompt := st.chat_input("请输入对账相关问题..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    
    # 检索 + 生成
    with st.chat_message("assistant"):
        with st.spinner("正在分析对账差异..."):
            # 1. 计算问题的嵌入向量
            q_emb = get_embedding(prompt)
            
            # 2. 计算相似度，检索最相关的 3 个知识块
            similarities = [cosine_similarity(q_emb, emb) for emb in embeddings]
            top_indices = sorted(range(len(similarities)), key=lambda i: similarities[i], reverse=True)[:3]
            context = "\n\n".join([chunks[i] for i in top_indices])
            
            # 3. 调用大模型生成回答
            answer = generate_answer(context, prompt)
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
