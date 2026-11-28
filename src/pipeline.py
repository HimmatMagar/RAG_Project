import os
from ingestion import DocsLoader
from chunking import Chunking
from indexing import VectorStore, PRESIST_DIR


class Pipeline:

    def run(self):
        if os.path.exists(PRESIST_DIR):
            return VectorStore().get_vector_store()

        loader = DocsLoader()
        docs = loader.LoadDocs("data/Rich-Dad-Poor-Dad-eBook.pdf")

        chunking = Chunking(docs)
        chunk = chunking.Chunk()

        return VectorStore(chunk=chunk).get_vector_store()



if __name__ == "__main__":
    pipeline = Pipeline()
    store = pipeline.run()
    print(store)