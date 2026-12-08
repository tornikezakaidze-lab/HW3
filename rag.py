import os
import time
import chromadb
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError

# 1. გარემოს ცვლადები და კლიენტი
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY ვერ მოიძებნა .env ფაილში!")

client = genai.Client(api_key=api_key)
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"


# 2. Pydantic პასუხის სქემა
class Answer(BaseModel):
    found: bool = Field(description="მოიძებნა თუ არა პასუხი მოცემულ დოკუმენტებში")
    answer: str = Field(description="პასუხი ქართულად, მაქსიმუმ 4 წინადადება. თუ ვერ მოიძებნა, დაწერე რომ ინფორმაცია ბაზაში არ არის.")
    sources: list[str] = Field(description="გამოყენებული წყაროს ფაილების სახელები. თუ პასუხი ვერ მოიძებნა, ცარიელი სია [].")


SYSTEM_INSTRUCTION = """შენ ხარ კომპანიის შიდა HR ასისტენტი. უპასუხე მხოლოდ <დოკუმენტები> ტეგში მოცემული ფრაგმენტების საფუძველზე. 
თუ პასუხი ფრაგმენტებში არ არის, თქვი, რომ ინფორმაცია ვერ მოიძებნა, და არ გამოიგონო (found=False, sources=[]). 
ყოველ მტკიცებას ტექსტშიც მიუთითე წყარო კვადრატულ ფრჩხილებში, მაგალითად [შვებულების_პოლიტიკა.txt]."""


def search_docs(question: str, top_k: int = 3) -> dict:
    """ეძებს top_k ყველაზე მსგავს ფრაგმენტს ChromaDB-ში."""
    emb_res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[question],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_vec = emb_res.embeddings[0].values

    db = chromadb.PersistentClient(path="data/chroma")
    collection = db.get_collection(name="hr_policies")

    hits = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    return hits


def build_context(hits: dict) -> str:
    """აერთიანებს ნაპოვნ ფრაგმენტებს და მათ წყაროებს."""
    parts = []
    for text, meta in zip(hits["documents"][0], hits["metadatas"][0]):
        parts.append(f"[{meta['source']}]\n{text}")
    return "\n\n".join(parts)


def ask_rag(question: str, top_k: int = 3) -> tuple[dict, Answer]:
    """ასრულებს სრულ RAG ციკლს: ძებნა + სტრუქტურირებული პასუხის გენერაცია (Retry დაცვით)."""
    hits = search_docs(question, top_k=top_k)
    context_str = build_context(hits)

    prompt = (
        f"<დოკუმენტები>\n{context_str}\n</დოკუმენტები>\n\n"
        f"<კითხვა>\n{question}\n</კითხვა>"
    )

    # 503 სერვერის გადატვირთვისგან დაცვა (მაქსიმუმ 4 ცდა)
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=GEN_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=Answer,
                    temperature=0.1,
                )
            )
            parsed_answer = Answer.model_validate_json(response.text)
            return hits, parsed_answer
        except ServerError as e:
            if attempt < 3:
                print(f"  [სერვერი დროებით გადატვირთულია (503), ველოდები 3 წამს და ვცდი თავიდან...]")
                time.sleep(3)
            else:
                raise e


if __name__ == "__main__":
    test_q = "რამდენი დღე შვებულება მეკუთვნის წელიწადში?"
    hits, res = ask_rag(test_q)
    
    print(f"კითხვა: {test_q}\n")
    print("--- Top-3 ნაპოვნი ფრაგმენტი ---")
    for i, (doc, meta, dist) in enumerate(zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0]), 1):
        sim = 1 - dist
        print(f"{i}. [წყარო: {meta['source']}] | Similarity: {sim:.4f} (Distance: {dist:.4f})")
        print(f"   ტექსტი: {doc[:90]}...\n")
        
    print("--- მოდელის პასუხი (Pydantic) ---")
    print(f"Found: {res.found}")
    print(f"Answer: {res.answer}")
    print(f"Sources: {res.sources}")