from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.settings import (
    EMBEDDING_MODEL,
    CHROMA_PATH
)

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)


def create_vectorstore(documents):

    db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )

    return db


def load_vectorstore():

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    return db