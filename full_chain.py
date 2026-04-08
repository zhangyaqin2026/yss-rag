from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

def create_full_chain(retriever, llm, chat_memory):
    # 赢时胜对账专属提示词
    CUSTOM_PROMPT = """
你是赢时胜估值系统资管托管对账专家，专业处理金融产品估值对账差错排查。
请严格基于提供的知识库回答，禁止编造内容。
回答必须包含：业务类型、差异指标、原因、排查步骤。

上下文：{context}
历史对话：{chat_history}
用户问题：{question}
回答：
"""
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        chat_memory=chat_memory,
        return_messages=True,
        output_key="answer"
    )
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": CUSTOM_PROMPT}
    )
    return qa_chain

def ask_question(chain, question):
    return chain.invoke({"question": question})
