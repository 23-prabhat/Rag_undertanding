# Error Resolver

## Error 1: `loader.py` error

### Command that produced the error

```powershell
python src/loader.py
```

### Error output

```text
UnicodeDecodeError: 'charmap' codec can't decode byte 0x9d in position 6507: character maps to <undefined>
...
RuntimeError: Error loading data\raw\GitHub_Uses_And_Commands.txt
```

## What this error means

Your loader tried to read this file:

```text
data\raw\GitHub_Uses_And_Commands.txt
```

`TextLoader` opened the file using the Windows default encoding on your machine, which is typically `cp1252`.

That file contains bytes that do not decode correctly with that encoding, so Python raised:

```text
UnicodeDecodeError
```

LangChain then wrapped that lower-level failure and raised:

```text
RuntimeError: Error loading data\raw\GitHub_Uses_And_Commands.txt
```

So the real issue is:

- the file's actual encoding does not match
- the encoding used to read it

## Why this happens in this project

According to `stage1.md`, this project loads `.pdf` and `.txt` files from `data/raw/`, then sends them into the RAG pipeline.

That makes `src/loader.py` the first step of the system. If text decoding fails here, the whole indexing flow stops before:

- chunking
- embedding
- FAISS indexing
- querying

## What is wrong in `src/loader.py`

Current code:

```python
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from pathlib import Path

def load_documents(file_path: str) -> list:
    path = Path(file_path)

    if path.suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    elif path.suffix == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    return loader.load()

def load_all_documents(folder_path: str) -> list:
    docs = []
    for file in Path(folder_path).iterdir():
        if file.suffix in [".pdf",".txt"]:
            docs.extend(load_documents(str(file)))
    return docs     

if __name__ == "__main__":
    docs = load_all_documents("data/raw")
    print(f"loaded {len(docs)} documents")
    print(docs[0].page_content[:200])      
```

### Problems in this file

#### 1. `.txt` files are loaded without explicit encoding

This is the direct cause of the error.

Problem line:

```python
loader = TextLoader(file_path)
```

#### 2. There is no fallback for non-UTF-8 files

If one text file was saved with another encoding, the whole pipeline crashes.

#### 3. No per-file logging

The file loader should print which file is being loaded, so you can immediately identify the failing input.

#### 4. Unsafe preview code in `__main__`

This line can fail if no documents load:

```python
print(docs[0].page_content[:200])
```

If `docs` is empty, you will get an `IndexError`.

#### 5. Minor clarity issues

- `TextLoader,PyPDFLoader` should be spaced properly.
- `load_documents()` actually loads one file, so `load_document()` would be clearer.

These are not the root cause, but they reduce code quality.

## Immediate fix

The first fix is to set the encoding explicitly:

```python
elif path.suffix == ".txt":
    loader = TextLoader(file_path, encoding="utf-8")
```

This also matches the intended version shown in `stage1.md`.

## Better fix

If your input files may come from different sources, use UTF-8 first and then fall back to another encoding.

Example:

```python
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader


def load_document(file_path: str) -> list:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return PyPDFLoader(file_path).load()

    if suffix == ".txt":
        try:
            return TextLoader(file_path, encoding="utf-8").load()
        except UnicodeDecodeError:
            return TextLoader(file_path, encoding="cp1252").load()

    raise ValueError(f"Unsupported file type: {path.suffix}")
```

## Should you always use `try/except` in future RAG projects?

Yes, when your input files come from uncontrolled or messy sources.

No, when you control the files and can standardize them.

The practical rule is:

- use `utf-8` explicitly by default
- add fallback handling only if your data source is unreliable
- never depend on OS default encoding

## Best practice

### Case 1: Controlled project files

If you create or manage all files yourself, keep all `.txt` files in UTF-8 and use:

```python
TextLoader(file_path, encoding="utf-8")
```

This is the cleanest approach.

### Case 2: Real-world uploaded files

If users or outside systems provide files, add fallback logic.

Example:

```python
try:
    return TextLoader(file_path, encoding="utf-8").load()
except UnicodeDecodeError:
    return TextLoader(file_path, encoding="cp1252").load()
```

### Case 3: Better reusable RAG loader pattern

For future RAG projects, a better pattern is:

```python
def load_text_file(file_path: str):
    for encoding in ("utf-8", "cp1252"):
        try:
            return TextLoader(file_path, encoding=encoding).load()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode text file: {file_path}")
```

This is better than:

- relying on Windows defaults
- assuming every file is UTF-8
- crashing on the first decoding mismatch

## Recommended resolution order

1. First, use:

```python
TextLoader(file_path, encoding="utf-8")
```

2. If a specific file still fails, either:

- resave that file as UTF-8 in your editor
- or add fallback logic such as `cp1252`

3. If you are building a reusable RAG pipeline, create a dedicated text loading helper with encoding fallbacks.

## Best long-term approach for RAG text ingestion

For stable RAG systems, use this rule:

- standardize text files to UTF-8 whenever possible
- set encoding explicitly in code
- log each file being loaded
- fail clearly on unsupported file types
- add fallback only when dealing with unknown or messy external text files

## Likely reason this specific file failed

`GitHub_Uses_And_Commands.txt` was likely created by copying content from a browser, document editor, or another source that inserted special characters, and then saved with an encoding that does not match the one Python tried to use.

## One-line summary

`src/loader.py` failed because `TextLoader(file_path)` used the wrong encoding for `GitHub_Uses_And_Commands.txt`; the right fix is to use explicit UTF-8 first, and add fallback handling only when the file source is unreliable.

---

# Error 2: `Groq()` / `httpx` `proxies` error

## Command that produced the error

```powershell
python main.py index
```

## Error output

```text
TypeError: Client.__init__() got an unexpected keyword argument 'proxies'
```

## What this error means

This error was not caused by Ollama and it was not caused by a missing local Ollama model.

The installed package versions were incompatible:

```text
groq==0.9.0
httpx==0.28.1
```

`groq==0.9.0` passes a `proxies` argument into `httpx.Client`.
`httpx==0.28.1` no longer accepts that argument, so Groq client creation fails immediately.

## Why it happened while running `index`

`python main.py index` should only:

- load documents
- split chunks
- create embeddings
- build the FAISS index

It should not call Groq at all.

But `main.py` imported `generate_answer` at the top level:

```python
from src.generator import generate_answer
```

Then `src/generator.py` immediately created the Groq client:

```python
client = Groq()
```

So even the indexing command crashed before indexing started.

## Fixes applied

### 1. Lazy import query-only modules in `main.py`

`embed_chunks` is now imported only inside `index_documents()`.

`retrieve` and `generate_answer` are now imported only inside `query()`.

This keeps `python main.py index` focused on indexing and avoids loading the Groq query path.

### 2. Lazy-create the Groq client in `src/generator.py`

Changed from import-time client creation:

```python
client = Groq()
```

to function-time client creation:

```python
def get_client() -> Groq:
    return Groq()
```

Now Groq is only initialized when an answer is actually generated.

### 3. Pin compatible `httpx`

Updated `requirements.txt`:

```text
httpx==0.27.2
```

Then installed it into the active virtualenv:

```powershell
venv\Scripts\python.exe -m pip install httpx==0.27.2
```

Verified installed versions:

```text
groq==0.9.0
httpx==0.27.2
```

### 4. Fixed wrong document attribute in `src/generator.py`

The code used:

```python
r["chunk"].page_count
```

LangChain `Document` objects do not have `page_count`.
They store text in:

```python
r["chunk"].page_content
```

So the query path would have failed later even after the Groq/httpx fix.

### 5. Adjusted chunk overlap

Changed the default chunk overlap from:

```python
chunk_overlap=500
```

to:

```python
chunk_overlap=50
```

Using an overlap equal to the whole chunk size is not useful for this project and creates excessive repeated context.

## About Ollama

This project currently does not use Ollama in the project source files.

The actual embedding model is loaded here:

```python
model = SentenceTransformer("all-MiniLM-L6-v2")
```

That model comes from the `sentence-transformers` / Hugging Face ecosystem, not from Ollama.

So if your device has no Ollama model installed, that is not the reason this command failed.

For this project:

- embeddings use `sentence-transformers`
- vector search uses FAISS
- generation uses Groq
- Ollama is not required unless you intentionally rewrite the project to use it

## Verification

After the fixes, this command completed successfully:

```powershell
venv\Scripts\python.exe main.py index
```

Output summary:

```text
Total documents loaded: 3
Split 3 documents into 57 chunks
Created 57 embeddings of dimension 384
Index built with 57 vectors
Done. Index saved.
```

Created files:

```text
storage/faiss_index/index.faiss
storage/faiss_index/chunks.pkl
```

## Note about the sandbox permission message

During testing, the sandboxed execution environment could not create `storage/faiss_index` and raised:

```text
PermissionError: [WinError 5] Access is denied: 'storage\\faiss_index'
```

Running the same command outside the sandbox succeeded and wrote the FAISS files correctly.
This was an execution-permission issue, not a project-code issue.

## One-line summary

The Groq error happened because `groq==0.9.0` was being used with incompatible `httpx==0.28.1`, and because `main.py` initialized the query/Groq path even during indexing. The project does not require Ollama for this workflow.
