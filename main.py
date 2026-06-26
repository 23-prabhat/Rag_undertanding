import sys
from pathlib import Path
from src.loader import load_all_document, load_document
from src.chunker import chunk_documnets
from src.vector_store import build_index, get_indexed_filenames, add_to_index

def index_documents():
    from src.embedder import embed_chunks

    print("Loading documents....")
    docs = load_all_document("data/raw")

    print("chunking...")
    chunks = chunk_documnets(docs)

    print("Embedding...")
    embeddings = embed_chunks(chunks)

    print("Building FAISS index...")
    build_index(embeddings,chunks)
    print("Done. Index saved.")

def add_documents(file_path: str = None):
    from src.embedder import embed_chunks

    indexed = get_indexed_filenames()
    if not indexed:
        print("No existing index found. Use 'python main.py index' first to build one.")
        return

    new_docs = []

    if file_path:
        target = Path(file_path)
        if not target.exists():
            print(f"File not found: {file_path}")
            return
        if target.suffix not in [".pdf", ".txt"]:
            print(f"Unsupported file type: {target.suffix}. Use .pdf or .txt files.")
            return
        if target.name in indexed:
            print(f"'{target.name}' is already indexed. Skipping.")
            return
        print(f"Loading: {target.name}")
        new_docs.extend(load_document(str(target)))
    else:
        print(f"Already indexed files: {indexed}")
        for file in Path("data/raw").iterdir():
            if file.suffix in [".pdf", ".txt"] and file.name not in indexed:
                print(f"Loading new: {file.name}")
                new_docs.extend(load_document(str(file)))

    if not new_docs:
        print("No new documents to add.")
        return

    print(f"New documents loaded: {len(new_docs)}")
    print("chunking...")
    new_chunks = chunk_documnets(new_docs)

    print("Embedding...")
    new_embeddings = embed_chunks(new_chunks)

    print("Appending to FAISS index...")
    add_to_index(new_embeddings, new_chunks)
    print("Done. Index updated.")

def query(question : str):
    from src.generator import generate_answer
    from src.retriever import retrieve

    print(f"\nQuestions: {question}")
    print("Retrieving relevant chunks...")
    chunks = retrieve(question, top_k = 3)

    print("\n---Retrived Chunks----")
    for i,r in enumerate(chunks):
        print(f"\n[{i+1}] Source : {r['source']} | Distance: {r['distance']:.4f}")
        print(r['chunk'].page_content[:200] + "...")

    print("\n---Answer---")
    answer = generate_answer(question, chunks)
    print(answer)

if __name__ == "__main__":
    if len(sys.argv)<2:
        print("Usage:")
        print("  python main.py index                        # build index from scratch")
        print("  python main.py add                          # add new files from data/raw/")
        print("  python main.py add path/to/file.pdf         # add a specific file")
        print("  python main.py query 'your question here'")
        sys.exit(1)

    if sys.argv[1] == "index":
        index_documents()
    elif sys.argv[1] == "add":
        path = sys.argv[2] if len(sys.argv) > 2 else None
        add_documents(path)
    elif sys.argv[1] == "query":
        query(" ".join(sys.argv[2:]))
