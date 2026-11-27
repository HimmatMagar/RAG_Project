from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunking:

    def __init__(self, docs: list[Document]):
        self.docs = docs


    def Chunk(self):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            add_start_index=True,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
        )

        chunks = splitter.split_documents(self.docs)
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = index

        return chunks


if __name__ == "__main__":
    chunking = Chunking()
    chunk = chunking.Chunk()
    print(chunk[2])