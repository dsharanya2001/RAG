"""Ingest PDF documents into the vector store."""

from backend.ingest.service import run_ingestion


def main():
    result = run_ingestion()
    print("\n--- Ingestion Summary ---")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
