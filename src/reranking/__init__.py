from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="mps",
    ):
        self.model = CrossEncoder(
            model_name,
            device=device,
        )

    def rerank(self, query, documents, top_n=5):
        if not documents:
            return []

        pairs = [
            (query, doc.page_content)
            for doc in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        return [
            Document(
                page_content=d.page_content,
                metadata={**d.metadata, "rerank_score": float(s)},
            )
            for d, s in ranked[:top_n]
        ]