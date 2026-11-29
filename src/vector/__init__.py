import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


PERSIST_DIR = "./CHROMA_DB"
COLLECTION_NAME = 'RAG-Assistant'

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

load_dotenv()
class VectorStore:
    def __init__(self, chunks = None):
        self.chunk = chunks

    def get_vector_store(self):
        # DB already exists: just load it
        if os.path.exists(PERSIST_DIR):
            return Chroma(
                persist_directory=PERSIST_DIR,
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
            )

        # First run: build it from chunks
        return Chroma.from_documents(
            documents=self.chunk,
            embedding=embeddings,
            persist_directory=PERSIST_DIR,
            collection_name=COLLECTION_NAME,
        )

if __name__ == "__main__":
    VectorStore()