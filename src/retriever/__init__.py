from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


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

    def get_hybrid_retriever(self, chunks, k = 5):
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = 5

        dense_retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )

        hybrid_search = EnsembleRetriever(
            retrievers=[bm25_retriever, dense_retriever],
            weights=[0.5, 0.5],
            c=60
        )
        return hybrid_search
    
if __name__ == "__main__":
    Retriever()
