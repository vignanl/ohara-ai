"""
Example: interactive query loop.
Usage: python examples/query_local.py
"""
from mimamsa.config import MimamsaConfig
from mimamsa import build_query_pipeline

config = MimamsaConfig.from_env()
pipeline = build_query_pipeline(config)

print("Mimamsa — type your question, Ctrl+C to exit.\n")
conv_id = "example-session"

while True:
    try:
        question = input("You: ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")
        break
    if not question:
        continue
    result = pipeline.query(question, conversation_id=conv_id)
    print(f"\nMimamsa ({result.elapsed_ms}ms):\n{result.answer}\n")
    for rc in result.sources:
        path = rc.chunk.metadata.get("source_path", "?")
        print(f"  [{rc.rerank_score:.2f}] {path}")
    print()
