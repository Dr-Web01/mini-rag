from rag import chunks, find_best_chunk, find_best_chunk_semantic

# (question, text the correct chunk must contain)
TESTS = [
    ("What instruments did prehistoric cultures use for music?", "bone flutes"),
    ("What are the oldest signs of humans making tunes?", "bone flutes"),
    ("Which traditions influenced Tang dynasty music?", "Central Asian"),
    ("How did ancient people make sound from bones?", "bone flutes"),
    ("Who invented the electric guitar?", "Les Paul"),
    ("who is the  first person to record sound?", "Édouard-Léon Scott de Martinville"),
    ("Whhen did the first person record sound?", "1857"),
    ("Who invented the phonograph?", "Thomas Edison"),
    ("When did Thomas Edison invent the phonograph?", "1877"),
    ("Who invented the first electric guitar?", "George Beauchamp"),
    ("When did George Beauchamp invent the first electric guitar?", "1931")
]

def hit_rate(retriever):
    hits = 0
    for question, must_contain in TESTS:
        chunk = retriever(question, chunks)
        ok = must_contain.lower() in chunk.lower()
        hits += ok
        print("PASS" if ok else "FAIL", "-", question)
    return hits / len(TESTS)

print(f"Keyword : {hit_rate(find_best_chunk):.0%}")
print(f"Semantic: {hit_rate(find_best_chunk_semantic):.0%}")