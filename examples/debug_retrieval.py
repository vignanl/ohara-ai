"""
Debug retrieval for a specific query — shows query type, strategy, and every chunk score.
Usage: python examples/debug_retrieval.py "your question here"
"""
import sys
from mimamsa.config import MimamsaConfig
from mimamsa import build_query_pipeline
from mimamsa.pipeline.router import classify
from mimamsa.pipeline.query import STRATEGIES

if len(sys.argv) < 2:
    print("Usage: python examples/debug_retrieval.py \"your question here\"")
    sys.exit(1)

query = sys.argv[1]
config = MimamsaConfig.from_env()
pipeline = build_query_pipeline(config)

query_type = classify(query)
print(f"\nQuery     : {query!r}")
print(f"Type      : {query_type}")

if query_type == "conversational":
    print("Strategy  : skip retrieval — answering conversationally")
    sys.exit(0)

strategy = STRATEGIES[query_type]
print(f"Strategy  : top_k_retrieve={strategy['top_k_retrieve']}, top_k_rerank={strategy['top_k_rerank']}, vector_threshold={strategy['vector_threshold']}\n")

ranked = pipeline.retrieval.retrieve(query, top_k=strategy["top_k_rerank"], top_k_retrieve=strategy["top_k_retrieve"])

if not ranked:
    print("No chunks retrieved — vector store may be empty or embedder is down.")
    sys.exit(0)

print(f"{'#':<4} {'rerank':>8} {'vector':>8}  {'pass':^6}  path")
print("-" * 80)
for i, c in enumerate(ranked):
    passed = c.vector_score >= strategy["vector_threshold"]
    path = c.chunk.metadata.get("source_path", "?")
    print(f"{i:<4} {c.rerank_score:>8.3f} {c.vector_score:>8.3f}  {'YES' if passed else 'NO':^6}  {path}")

passing = [c for c in ranked if c.vector_score >= strategy["vector_threshold"]]
print(f"\n{len(passing)}/{len(ranked)} chunks pass the threshold.\n")

if passing:
    top = passing[0]
    print(f"Top chunk (chunk_index={top.chunk.metadata.get('chunk_index', '?')}):")
    print("-" * 40)
    print(top.chunk.text[:400])
else:
    print("No chunks pass — LLM will answer without document context.")
    print("\nAll retrieved chunk texts:")
    for i, c in enumerate(ranked[:3]):
        print(f"\n--- chunk {i} (vector={c.vector_score:.3f}) ---")
        print(c.chunk.text[:300])
