from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.vectorstore import load_vectorstore
from app.euri import get_llm
from app.reranker import Reranker

class ResearchRAG:

    def __init__(self):

        self.db = load_vectorstore()

        self.retriever = self.db.as_retriever(
            search_kwargs={"k": 20}
        )
        self.reranker = Reranker()
        self.llm = get_llm()

        self.prompt = ChatPromptTemplate.from_template(
            """
You are an AI research assistant.

Answer the question using only the context below.

Context:
{context}

Question:
{question}
"""
        )

        self.chain = (
            self.prompt
            | self.llm
            | StrOutputParser()
        )

    def ask(self, question: str):

        docs = self.retriever.invoke(question)

        docs = self.reranker.rerank(
            question,
            docs,
            top_k=5
        )

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

        answer = self.chain.invoke(
            {
                "context": context,
                "question": question
            }
        )

        sources = []

        for doc in docs:

            sources.append(
                {
                    "source":
                    doc.metadata.get(
                        "source",
                        "unknown"
                    ),

                    "page":
                    doc.metadata.get(
                        "page",
                        "unknown"
                    )
                }
            )

        return {
            "answer": answer,
            "sources": sources
        }