import os
from ingestion import DocsLoader
from chunking import Chunking
from indexing import VectorStore, PRESIST_DIR
from retriever import Retriever


class Pipeline:

    def __init__(self):
        self.db = None
        self.retriever = None
        self.generator = None

    def _build_db(self):
        """
        Load/chunk/index only if the DB doesn't exist yet.
        """
        if os.path.exists(PRESIST_DIR):
            self.db = VectorStore().get_vector_store()
        else:
            docs = DocsLoader().LoadDocs("data/Rich-Dad-Poor-Dad-eBook.pdf")
            chunks = Chunking(docs).Chunk()
            self.db = VectorStore(chunks=chunks).get_vector_store()
        return self.db

    def _retriever(self):
        if self.retriever is None:
            db = self._build_db()
            self.retriever = Retriever(vector_store=db).get_retriever()
            context = self.retriever.invoke("what is assets?")
            return context


if __name__ == "__main__":
    pipeline = Pipeline()
    result = pipeline._retriever()
    for r in result:
        print(f"[Page {r.metadata['page_label']}] {r.page_content[:150]}...\n")