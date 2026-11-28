from ingestion import DocsLoader
from chunking import Chunking


class Pipeline:

    def run(self):
        loader = DocsLoader()
        docs = loader.LoadDocs("data/Rich-Dad-Poor-Dad-eBook.pdf")

        chunking = Chunking(docs=docs)
        chunk = chunking.Chunk(chunking)


if __name__ == "__main__":
    pipeline = Pipeline()
    pipeline.run()