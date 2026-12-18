import time
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()
def chunk_text(text, chunk_size, overlap):
    """
    Splits the input text into chunks of specified size.

    Args:
        text (str): The input text to be chunked.
        chunk_size (int): The size of each chunk.
        overlap (int): The number of characters to overlap between chunks.

    Returns:
        list: A list containing the text chunks.
    """
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]
with open('notes.txt', 'r', encoding='utf-8') as file:
    text = file.read()
chunks = chunk_text(text, 500, 100)  # Define the size of each chunk

STOPWORDS = {"the", "a", "an", "and", "or","how","did","make","people", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "it", "its", "as", "from"}

def words(text):
    """
    Splits the input text into a list of words, removing punctuation and converting to lowercase.

    Args:
        text (str): The input text."""
    results =set()
    for w in text.lower().split():
        w = w.strip(",.!?;:\"'()[]{}<>")
        if w.endswith("'s") and len(w) > 3:
            w = w[:-1]
        if w not in STOPWORDS:
            results.add(w)
    return results

def score(question, chunk):
    return len(words(question) & words(chunk))
def find_best_chunk(question, chunks):
    return max(chunks, key=lambda chunk: score(question, chunk))
if __name__ == "__main__":
    questions = ["What instruments did prehistoric cultures use for music?",
             "How did ancient people make sound from bones?",
            "Which traditions influenced Tang dynasty music?",
            "what are the oldest signs of human making tunes?"]
from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')
chunk_embeddings = model.encode(chunks)

def find_best_chunk_semantic(question, chunks):
    question_embedding = model.encode([question])
    scores = util.cos_sim(question_embedding, chunk_embeddings)[0]
    best_chunk_idx = scores.argmax().item()
    return chunks[best_chunk_idx]

def answer(question):
    context = find_best_chunk_semantic(question, chunks)
    prompt = f"""Answer the question based on the following context.
If the context does not contain the answer, say "I don't know".

Context: {context}

Question: {question}
Answer:"""
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=prompt,
            )
            return response.text
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(10)
    return "I don't know"
if __name__ == "__main__":
    questions.append("Who invented the electric guitar?")

if __name__ == "__main__":
    for q in questions:
        print("Q.", q)
        print("A.", answer(q))
        print()
