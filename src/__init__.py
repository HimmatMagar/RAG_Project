import os
from src.ingestion import DocsLoader
from src.chunking import Chunking
from src.vector import VectorStore, PERSIST_DIR
from src.retriever import Retriever
from src.generation import Generation
from src.reranking import CrossEncoderReranker


class Pipeline:

    def __init__(self, docs_path: str | None = None):
        self.docs_path = docs_path
        self.db = None
        self.retriever = None
        self.reranker = CrossEncoderReranker()

    def _db_ready(self) -> bool:
        return os.path.isdir(PERSIST_DIR) and bool(os.listdir(PERSIST_DIR))

    def _build_db(self):
        if self._db_ready():
            self.db = VectorStore().get_vector_store()
        else:
            if not self.docs_path:
                raise ValueError("No persisted DB and no docs_path provided.")
            docs = DocsLoader().load_docs(file_path=self.docs_path)
            chunks = Chunking(docs).chunk()
            self.db = VectorStore(chunks=chunks).get_vector_store()
        return self.db

    def _retriever(self):
        if self.retriever is None:
            self.retriever = Retriever(vector_store=self._build_db()).get_retriever()
        return self.retriever

    def invoke(self, query):
        candidates = self._retriever().invoke(query)
        reranked_context = self.reranker.rerank(query, documents=candidates)

        if not reranked_context:
            return {"query": query, "answer": "No relevant context found.",
                    "context": [], "sources": []}

        answer = Generation().invoke(query=query, context=reranked_context)

        return {
            'query': query,
            'answer': answer,
            "context": [
                doc.page_content for doc in reranked_context
            ],
            "sources": [
                {
                    "source": doc.metadata.get("source"),
                    "page": doc.metadata.get("page")
                }
                for doc in reranked_context
            ]
        }

if __name__ == "__main__":
    pipeline = Pipeline(docs_path="data/Rich-Dad-Poor-Dad-eBook.pdf")
    result = pipeline.invoke("What is an assets")
    print(result)