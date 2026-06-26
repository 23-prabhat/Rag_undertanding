from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_documnets(documents : list , chunk_size: int = 500 , chunk_overlap: int = 50) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function = len,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks

# if __name__ == "__main__":
#     from loader import load_all_document

#     docs = load_all_document("data/raw")
#     chunks = chunk_documnets(docs)

#     print(f"created {len(chunks)} chunks")
#     if chunks:
#         print(chunks[0].page_content[:300])
