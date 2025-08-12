# app/utils/load_docs.py

import os
from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_markdown_documents(folder_path="data"):
    """
    Loads all markdown (.md) files from the given folder
    and splits them into smaller chunks for embedding.
    """
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    # Load .md files
    loader = DirectoryLoader(folder_path, glob="**/*.md")
    documents = loader.load()

    if not documents:
        raise ValueError(f"No markdown files found in {folder_path}")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # characters per chunk
        chunk_overlap=200,  # overlap for context continuity
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    # Quick test
    docs = load_markdown_documents()
    print(f"Loaded {len(docs)} chunks.")
    print("First chunk preview:")
    print(docs[0].page_content)
