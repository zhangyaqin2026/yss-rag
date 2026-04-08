from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_docs(docs):
    return RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
        separators=["\n\n", "\n", "。", "，", "、", " "]
    ).split_documents(docs)
