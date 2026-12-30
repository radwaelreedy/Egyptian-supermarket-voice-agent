import sys

from langchain_groq import ChatGroq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import settings


def retrieve(
    client: QdrantClient,
    embedder: SentenceTransformer,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """Embed the query and return the top-k most similar chunks from Qdrant."""
    query_vector = embedder.encode(query).tolist()

    hits = client.query_points(
        collection_name=settings.collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    return [{**hit.payload, "score": round(hit.score, 4)} for hit in hits.points]


def build_context(retrieved_chunks: list[dict]) -> str:
    """Build a context string from retrieved chunks."""
    parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        parts.append(f"[Source {i}]\n{chunk['chunk_text']}")
    return "\n\n---\n\n".join(parts)


def rag(query: str, top_k: int = 5, client=None, embedder=None):
    """
    End-to-end RAG pipeline:
      1. Retrieve relevant chunks from Qdrant
      2. Format as context
      3. Send context + query to Groq LLM

    Returns:
        tuple: (answer_text, context_used)
    """
    if embedder is None:
        embedder = SentenceTransformer(settings.embedding_model)
    if client is None:
        client = QdrantClient(path=settings.qdrant_path)

    # Step 1 — Retrieve
    chunks = retrieve(client, embedder, query, top_k=top_k)
    if not chunks:
        return ("مش لاقي الصنف ده في قايمة الأسعار.", "")

    # Step 2 — Build context
    context = build_context(chunks)

    # Step 3 — Generate answer
    system_prompt = (
        "إنت مساعد في سوبر ماركت مصري.\n"
        "رد بالعامية المصرية ومن المعلومات اللي تحت بس.\n"
        "لو الصنف مش موجود في المعلومات، قول إنه مش موجود. وعمرك ما تخمّن سعر.\n"
        "قول حجم العبوة مع السعر، بالجنيه المصري.\n"
        "خلي ردودك قصيرة وزي الكلام العادي."
    )

    user_message = f"Context:\n{context}\n\nQuestion: {query}"

    llm = ChatGroq(
        model=settings.groq_model,
        temperature=0.2,
    )
    messages = [
        ("system", system_prompt),
        ("user", user_message),
    ]

    response = llm.invoke(messages)
    return response.content, context


def main():
    """CLI interface for testing RAG independently."""
    # Reuse the connection opened by tools.py: local Qdrant allows only one client.
    from langchain_agent.tools import embedder, qdrant

    # Allow Arabic output on the Windows terminal.
    sys.stdout.reconfigure(encoding="utf-8")

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "كيلو الرز بكام؟"

    print(f"Question: {query}\n")
    print("Generating answer...\n")

    answer, context = rag(query, client=qdrant, embedder=embedder)

    print(f"ANSWER:\n{answer}")
    print(f"\n{'='*60}")
    print(f"\nSOURCES:\n{context}")


if __name__ == "__main__":
    main()