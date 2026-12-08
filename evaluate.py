from rag import ask_rag

# 5 სატესტო კითხვა (4 ბაზიდან + 1 ბაზის გარეთ)
TEST_QUESTIONS = [
    {
        "question": "რამდენი დღე ანაზღაურებადი შვებულება მეკუთვნის წელიწადში და რამდენი დღის გადატანა შემიძლია მომდევნო წელს?",
        "expected": "შვებულების_პოლიტიკა.txt"
    },
    {
        "question": "რა თანხაა გამოყოფილი ყოველთვიურად ფიტნეს-ბიუჯეტისთვის და როდემდე უნდა წარვადგინო ქვითარი?",
        "expected": "ბენეფიტების_პაკეტი.txt"
    },
    {
        "question": "რომელი დღეებია სავალდებულო ოფისში მუშაობისთვის და რა თანხა გამოიყოფა სახლის სამუშაო სივრცისთვის?",
        "expected": "დისტანციური_მუშაობა.txt"
    },
    {
        "question": "რა პირობებით შემიძლია ოჯახის წევრების ჩართვა კორპორატიულ დაზღვევაში?",
        "expected": "ბენეფიტების_პაკეტი.txt"
    },
    {
        "question": "რომელ რიცხვში ირიცხება ყოველთვიური ხელფასი და რა არის ოფისის Wi-Fi-ის პაროლი?",
        "expected": "ბაზის გარეთ (არ ვიცი)"
    }
]


def run_evaluation():
    print("=" * 80)
    print("მინი-RAG სისტემის ტესტირება 5 კითხვაზე (Top-3 ფრაგმენტი + Pydantic პასუხი)")
    print("=" * 80)

    in_domain_top_scores = []
    out_of_domain_top_score = None

    for idx, item in enumerate(TEST_QUESTIONS, 1):
        q = item["question"]
        exp = item["expected"]
        hits, res = ask_rag(q, top_k=3)

        print(f"\nკითხვა #{idx}: {q}")
        print(f"მოსალოდნელი წყარო: {exp}")
        print("-" * 60)
        print("Top-3 ნაპოვნი ფრაგმენტი:")

        top_sim = 0.0
        for rank, (doc, meta, dist) in enumerate(zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0]), 1):
            sim = 1 - dist
            if rank == 1:
                top_sim = sim
            snippet = doc.replace("\n", " ")[:85]
            print(f"  {rank}. [{meta['source']}] | Similarity: {sim:.4f} (Distance: {dist:.4f}) -> \"{snippet}...\"")

        if "ბაზის გარეთ" in exp:
            out_of_domain_top_score = top_sim
        else:
            in_domain_top_scores.append(top_sim)

        print("\nმოდელის პასუხი (Answer Schema):")
        print(f"  • Found:   {res.found}")
        print(f"  • Answer:  {res.answer}")
        print(f"  • Sources: {res.sources}")
        print("=" * 80)

    # მსგავსების ქულების შეჯამება
    avg_in_domain = sum(in_domain_top_scores) / len(in_domain_top_scores)
    print("\n📊 მსგავსების ქულების (Similarity) შედარება:")
    print(f"  • ბაზაში არსებული კითხვების Top-1 საშუალო Similarity: {avg_in_domain:.4f} (მინ: {min(in_domain_top_scores):.4f}, მაქს: {max(in_domain_top_scores):.4f})")
    print(f"  • ბაზის გარეთ არსებული კითხვის Top-1 Similarity:       {out_of_domain_top_score:.4f}")


if __name__ == "__main__":
    run_evaluation()