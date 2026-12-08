import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from documents import get_all_chunks

# 1. ვტვირთავთ გარემოს ცვლადებს და ვქმნით Gemini კლიენტს
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY ვერ მოიძებნა .env ფაილში!")

client = genai.Client(api_key=api_key)
EMBED_MODEL = "gemini-embedding-001"


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """ტექსტების სიას გარდაქმნის ვექტორებად gemini-embedding-001 მოდელით."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type)
    )
    return [e.values for e in result.embeddings]


def build_index():
    """ქმნის ან ანახლებს ლოკალურ ChromaDB ბაზას HR ფრაგმენტებით."""
    chunks = get_all_chunks()
    texts = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"]} for c in chunks]
    ids = [f"chunk-{i}" for i in range(len(chunks))]

    print(f"მიმდინარეობს {len(texts)} ფრაგმენტის ვექტორიზაცია ({EMBED_MODEL})...")
    embeddings = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    # ვქმნით ლოკალურ ბაზას data/chroma საქაღალდეში კოსინუსური მსგავსებით
    db = chromadb.PersistentClient(path="data/chroma")
    
    # თუ კოლექცია უკვე არსებობს, ვშლით რომ თავიდან სუფთად ჩაიწეროს
    try:
        db.delete_collection(name="hr_policies")
    except Exception:
        pass

    collection = db.create_collection(
        name="hr_policies",
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print(f"წარმატება! ChromaDB კოლექციაში ('hr_policies') შენახულია {collection.count()} ფრაგმენტი.")


if __name__ == "__main__":
    build_index()