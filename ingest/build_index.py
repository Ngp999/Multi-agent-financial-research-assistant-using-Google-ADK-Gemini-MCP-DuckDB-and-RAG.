import json
import chromadb
from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL, QUERY_PREFIX, CHROMA_PATH, COLLECTION

CHUNKS_PATH = "data/chunks.jsonl"
BATCH = 64

model = SentenceTransformer(EMBED_MODEL)
print("Model max tokens:", model.max_seq_length)

with open(CHUNKS_PATH, encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]
print("Chunks loaded:", len(chunks))

# how many chunks exceed the model's token limit?
tok = model.tokenizer
too_long = sum(
    1 for c in chunks[::10]
    if len(tok(c["text"], add_special_tokens=True)["input_ids"]) > model.max_seq_length
)
print(f"Sampled chunks over the token limit: {too_long} of {len(chunks[::10])}")

client = chromadb.PersistentClient(path=CHROMA_PATH)
try:
    client.delete_collection(COLLECTION)
except Exception:
    pass
col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

for i in range(0, len(chunks), BATCH):
    batch = chunks[i:i + BATCH]
    embs = model.encode([c["text"] for c in batch], normalize_embeddings=True).tolist()
    col.add(
        ids=[c["id"] for c in batch],
        documents=[c["text"] for c in batch],
        embeddings=embs,
        metadatas=[{
            "ticker": c["ticker"],
            "fiscal_year": c["fiscal_year"],
            "section": c["section"],
            "section_name": c["section_name"],
            "page": c["page"],
        } for c in batch],
    )
    print(f"  indexed {min(i + BATCH, len(chunks))}/{len(chunks)}")

print("Collection count:", col.count())

# ---- test searches ----
def search(query, ticker=None, k=3):
    q = model.encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    where = {"ticker": ticker} if ticker else None
    r = col.query(query_embeddings=q, n_results=k, where=where)
    print(f"\nQ: {query}  [{ticker or 'all'}]")
    for doc, m in zip(r["documents"][0], r["metadatas"][0]):
        print(f"  {m['ticker']} FY{m['fiscal_year']} {m['section']} p.{m['page']}: {doc[:150]}...")

search("risks from export controls on chips", ticker="NVDA")
search("what drives revenue growth", ticker="AMZN")
search("foreign currency exchange risk", ticker="AAPL")