from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


DB =  "./CHROMA_DB"

class Retriever:

    def __init__(self, vector_store):
        self.vector_store = vector_store


    def get_retriever(self, k = 5):
        return self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )


if __name__ == "__main__":
    Retriever()
