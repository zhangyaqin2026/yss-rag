from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from llm import get_llm

def get_rag_chain(retriever):
    llm = get_llm()

    # 赢时胜估值对账专属提示词，严格基于知识库回答
    template = """你是赢时胜估值系统资管托管对账专家，专门处理金融产品估值对账差错排查。
请严格基于提供的知识库内容，回答用户关于对账差错的问题，必须包含：
1. 差错对应的业务类型（股票/债券等）
2. 差异涉及的管控指标（成本/应计利息/应收股利/减值准备等）
3. 按优先级排序的可能原因
4. 可执行的排查步骤
禁止编造知识库以外的内容，回答需严谨、专业，符合金融对账规范。

上下文：{context}
问题：{question}
"""
    prompt = ChatPromptTemplate.from_template(template)

    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )