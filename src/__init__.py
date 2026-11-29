import os
from src.ingestion import DocsLoader
from src.chunking import Chunking
from src.vector import VectorStore, PRESIST_DIR
from src.retriever import Retriever
from src.generation import Generation


class Pipeline:

    def __init__(self):
        self.db = None
        self.retriever = None

    def _build_db(self, docs:str = None):
        """
        Load/chunk/index only if the DB doesn't exist yet.
        """
        if os.path.exists(PRESIST_DIR):
            self.db = VectorStore().get_vector_store()
        else:
            docs = DocsLoader().LoadDocs(file_path=docs)
            chunks = Chunking(docs).Chunk()
            self.db = VectorStore(chunks=chunks).get_vector_store()
        return self.db

    def _retriever(self):
        if self.retriever is None:
            db = self._build_db()
            self.retriever = Retriever(vector_store=db).get_retriever()
        return self.retriever

    def invoke(self, query):
        retriever = self._retriever()
        context = retriever.invoke(query)
        result = Generation().invoke(query=query, context=context)
        return {
            'query': query,
            'answer': result,
            "context": [
                doc.page_content for doc in context
            ],
            "sources": [
                {
                    "source": doc.metadata.get("source"),
                    "page": doc.metadata.get("page")
                }
                for doc in context
            ]
        }

if __name__ == "__main__":
    pipeline = Pipeline()
    result = pipeline.invoke("What is an assets")
    print(result['sources'])