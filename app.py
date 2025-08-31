import os
import bs4
from dotenv import load_dotenv

# --- Load .env keys ---
load_dotenv()

# --- LangChain / components ---
from langchain import hub
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ========== INDEXING ==========
# 1) Load a web page as documents
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
docs = loader.load()
print(f"Loaded {len(docs)} document(s)")

# 2) Split documents into chunks (so retrieval can find relevant parts)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)
print(f"Created {len(splits)} chunks")

# 3) Embed + store in a vector DB (Chroma)
# Tip: Use a modern embedding model; defaults work but being explicit is clearer.
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings  # <-- modern Chroma keyword
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ========== RETRIEVAL + GENERATION ==========
# 4) A good ready-made prompt from the LangChain Hub
prompt = hub.pull("rlm/rag-prompt")

# 5) The chat model (pick a currently-available one)
# If "gpt-3.5-turbo" is unavailable for you, try "gpt-4o-mini".
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 6) Post-processing: combine retrieved chunks into a single context string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 7) Chain = (retrieve context) -> (fill prompt) -> (ask model) -> (string output)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 8) Ask a question
question = "What is Task Decomposition?"
print(f"\nQ: {question}\n")
answer = rag_chain.invoke(question)
print("A:", answer)
