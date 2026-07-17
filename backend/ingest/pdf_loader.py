from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def process_all_pdfs(pdf_directory: str | Path) -> list:
    """Load all PDF files from a directory recursively."""
    all_documents = []
    pdf_dir = Path(pdf_directory)
    pdf_files = list(pdf_dir.glob("**/*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}")
        return all_documents

    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"

            all_documents.extend(documents)
            print(f"Loaded {len(documents)} pages from {pdf_file.name}")
        except Exception as e:
            print(f"Error loading {pdf_file.name}: {e}")

    return all_documents
