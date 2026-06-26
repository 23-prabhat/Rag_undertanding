from langchain_community.document_loaders import TextLoader, PyPDFLoader
from pathlib import Path

def load_document(file_path: str) -> list:
    path = Path(file_path)

    if path.suffix == ".pdf":
        loader = PyPDFLoader(file_path)
        return loader.load()
    
    if path.suffix == ".txt":
        try:
            return TextLoader(file_path, encoding="utf-8").load()
        except Exception:
            return TextLoader(file_path, encoding="cp1252").load()
    
    raise ValueError(f"Unsupported file type: {path.suffix}")
    

def load_all_document(folder_path: str) -> list:
    docs = []
    for file in Path(folder_path).iterdir():
        if file.suffix in [".pdf",".txt"]:
            print(f"Loading: {file.name}")
            docs.extend(load_document(str(file)))
    print(f"Total documents loaded: {len(docs)}")
    return docs     

# if __name__ == "__main__":
#     docs = load_all_document("data/raw")
#     print(f"loaded {len(docs)} documents")
#     if docs:
#         print(docs[0].page_content[:200])      