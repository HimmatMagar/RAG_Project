from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


class DocsLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

    def LoadDocs(self, file_path: str) -> list[Document]:
        document = []
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            loader = PyPDFLoader(file_path=str(path))
        elif suffix in {'.txt', '.md'}:
            loader = TextLoader(file_path=str(path), encoding="utf-8")
        else:
            raise ValueError("Unsupported file type: {suffix}")

        docs = loader.load()
        document.extend(docs)
        return document


if __name__ == "__main__":
    loader = DocsLoader()
    docs = loader.LoadDocs("data/Rich-Dad-Poor-Dad-eBook.pdf")
    print(docs[70].metadata)
    print("*" * 80)
    print(docs[70].page_content)