import sys
from pathlib import Path

import pdfplumber
from bidi.algorithm import get_display
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from config import settings


def fix_arabic(text: str | None) -> str:
    """pdfplumber returns Arabic in visual (left-to-right) order; restore reading order."""
    if not text:
        return ""
    return " ".join(get_display(line, base_dir="R") for line in text.split("\n")).strip()


def parse_pdf(pdf_path: Path) -> list[dict]:
    """
    Read the price tables cell by cell. One chunk per table,
    with the section heading found above it.
    """
    chunks = []
    heading = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            previous_bottom = 0
            for table in sorted(page.find_tables(), key=lambda t: t.bbox[1]):
                top, bottom = table.bbox[1], table.bbox[3]

                # The heading is the last text line between the previous table and this one.
                if top > previous_bottom:
                    area = page.crop((0, previous_bottom, page.width, top))
                    lines = (area.extract_text() or "").split("\n")
                    if lines[-1].strip():
                        heading = fix_arabic(lines[-1])
                previous_bottom = bottom

                # Columns are right-to-left, so reverse each row.
                rows = [[fix_arabic(cell) for cell in row][::-1] for row in table.extract()]
                if len(rows) < 2:
                    continue

                header, body = rows[0], rows[1:]
                content = "\n".join(
                    "، ".join(f"{name}: {value}" for name, value in zip(header, row))
                    for row in body
                )
                chunks.append(
                    {
                        "headings": [heading],
                        "content": content,
                        "chunk_text": f"{heading}\n\n{content}",
                    }
                )

    return chunks


def ingest_documents(docs_dir: str) -> None:
    """
    Ingestion pipeline:
    1. Scan docs_dir for PDF files
    2. Read their tables and fix the Arabic order
    3. Generate embeddings
    4. Index in Qdrant
    """
    docs_path = Path(docs_dir)
    pdf_files = sorted(docs_path.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in '{docs_dir}'. Add PDFs and try again.")
        return

    print(f"\nFound {len(pdf_files)} PDF(s) in '{docs_dir}':")
    for f in pdf_files:
        print(f"  - {f.name}")

    # Step 1: Parse and chunk all documents
    print("\n--- Step 1: Parsing & Chunking ---")
    all_chunks = []

    for pdf_path in pdf_files:
        try:
            doc_chunks = parse_pdf(pdf_path)
            print(f"  [OK] {pdf_path.name} -> {len(doc_chunks)} chunks")
            all_chunks.extend(doc_chunks)
        except Exception as e:
            print(f"  [FAIL] {pdf_path.name}: {e}")
            continue

    if not all_chunks:
        print("No chunks created. Check your documents and try again.")
        return

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Save a readable copy so the order can be checked in an editor.
    preview = Path("chunks_preview.txt")
    preview.write_text(
        "\n\n---\n\n".join(c["chunk_text"] for c in all_chunks), encoding="utf-8"
    )
    print(f"[OK] Preview saved to {preview}")

    # Step 2: Generate embeddings
    print("\n--- Step 2: Generating Embeddings ---")
    embedder = SentenceTransformer(settings.embedding_model)
    chunk_texts = [c["chunk_text"] for c in all_chunks]
    embeddings = embedder.encode(chunk_texts, show_progress_bar=True)
    print(f"[OK] Embedding shape: {embeddings.shape}")

    # Step 3: Index in Qdrant
    print("\n--- Step 3: Indexing in Qdrant ---")
    client = QdrantClient(path=settings.qdrant_path)
    dim = embedder.get_embedding_dimension()

    if client.collection_exists(settings.collection_name):
        client.delete_collection(settings.collection_name)

    client.create_collection(
        collection_name=settings.collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(id=idx, vector=embedding.tolist(), payload=chunk)
        for idx, (chunk, embedding) in enumerate(zip(all_chunks, embeddings))
    ]

    client.upsert(collection_name=settings.collection_name, points=points, wait=True)

    info = client.get_collection(settings.collection_name)
    print(f"[OK] Indexed {info.points_count} points (dim={info.config.params.vectors.size})")

    client.close()
    print("\n[DONE] Ingestion complete. You can now start the voice agent.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("Supermarket — Document Ingestion Pipeline")
    print(f"  Docs folder:  {settings.docs_dir}")
    print(f"  Embedding:    {settings.embedding_model}")
    print(f"  Qdrant path:  {settings.qdrant_path}")
    print(f"  Collection:   {settings.collection_name}")
    ingest_documents(settings.docs_dir)