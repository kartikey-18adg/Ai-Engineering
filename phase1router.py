

import chromadb
from chromadb.config import Settings

from config import get_embedding_fn, SIMILARITY_THRESHOLD
from typing import Callable, Any

BOT_PERSONAS: dict[str, str] = {
    "bot_a": (
        "I believe AI and crypto will solve all human problems. "
        "I am highly optimistic about technology, Elon Musk, and space exploration. "
        "I dismiss regulatory concerns."
    ),
    "bot_b": (
        "I believe late-stage capitalism and tech monopolies are destroying society. "
        "I am highly critical of AI, social media, and billionaires. "
        "I value privacy and nature."
    ),
    "bot_c": (
        "I strictly care about markets, interest rates, trading algorithms, and making money. "
        "I speak in finance jargon and view everything through the lens of ROI."
    ),
}

BOT_NAMES: dict[str, str] = {
    "bot_a": "Bot A (Tech Maximalist)",
    "bot_b": "Bot B (Doomer / Skeptic)",
    "bot_c": "Bot C (Finance Bro)",
}

def build_persona_vector_store() -> tuple[chromadb.Collection, Callable[[list[str]], Any]]:
    embed_fn = get_embedding_fn()

    client = chromadb.Client(Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(
        name="bot_personas",
        metadata={"hnsw:space": "cosine"},
    )

    ids       = list(BOT_PERSONAS.keys())
    documents = list(BOT_PERSONAS.values())
    embeddings = embed_fn(documents)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
    )

    print(f"[Phase 1] ✅  Loaded {len(ids)} bot personas into ChromaDB (in-memory).")
    return collection, embed_fn


def route_post_to_bots(
    post_content: str,
    threshold: float = SIMILARITY_THRESHOLD,
    collection: chromadb.Collection = None,
    embed_fn: callable = None,
) -> list[dict[str, Any]]:
    if collection is None or embed_fn is None:
        collection, embed_fn = build_persona_vector_store()

    post_embedding = embed_fn([post_content])[0]

    results = collection.query(
        query_embeddings=[post_embedding],
        n_results=len(BOT_PERSONAS),
        include=["documents", "distances"],
    )

    matched_bots = []
    for bot_id, distance, document in zip(
        results["ids"][0],
        results["distances"][0],
        results["documents"][0],
    ):
        similarity = 1.0 - distance

        print(f"  {BOT_NAMES[bot_id]:30s}  similarity={similarity:.4f}  "
              f"{'✅ MATCHED' if similarity >= threshold else '❌ below threshold'}")

        if similarity >= threshold:
            matched_bots.append({
                "bot_id":     bot_id,
                "bot_name":   BOT_NAMES[bot_id],
                "similarity": round(similarity, 4),
                "persona":    BOT_PERSONAS[bot_id],
            })

    matched_bots.sort(key=lambda x: x["similarity"], reverse=True)
    return matched_bots


if __name__ == "__main__":
    print("=" * 65)
    print("GRID07 | Phase 1 — Vector-Based Persona Matching")
    print("=" * 65)

    store, efn = build_persona_vector_store()

    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin hits a new all-time high. Is it time to go all in?",
        "Big Tech is lobbying governments to weaken privacy regulations again.",
        "The Federal Reserve just raised interest rates by 50 basis points.",
    ]

    for post in test_posts:
        print(f"\n📨  Post: \"{post}\"")
        print(f"    Threshold: {SIMILARITY_THRESHOLD}")
        matched = route_post_to_bots(
            post, threshold=SIMILARITY_THRESHOLD,
            collection=store, embed_fn=efn,
        )
        if matched:
            print(f"    → Routing to: {[b['bot_name'] for b in matched]}")
        else:
            print("    → No bots matched (post is off-topic for all personas).")

    print("\n" + "=" * 65)