 # Mini RAG

Ask questions about a text file and get answers grounded in that text.
If the document doesn't contain the answer, the app says so instead of guessing.

## How it works

1. **Chunk:** split the document into 500-character pieces with 100 characters of overlap.
2. **Embed:** turn each chunk into a vector with `all-MiniLM-L6-v2` (sentence-transformers).
3. **Retrieve:** embed the question and pick the closest chunk by cosine similarity.
4. **Answer:** send the chunk and question to Gemini, instructed to answer only from that context.

Semantic retrieval finds the right chunk even when the wording differs:
"What are the oldest signs of humans making tunes?" matches a passage about
bone flutes, although the word "tunes" never appears.

## Run it

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your Gemini API key in .env
python rag.py
```

## Example

```
Q: What are the oldest signs of human making tunes?
A: Evidence of bone flutes dating to c. 38,000 BC of the Upper Paleolithic.

Q: Who invented the electric guitar?
A: I don't know.
```

## Limitations

- Fixed-size chunking can split sentences; only the single best chunk is used.
- Tested on one short document.

## Sample text

`notes.txt` is excerpted from Wikipedia's article on music. Replace it with your own document.
