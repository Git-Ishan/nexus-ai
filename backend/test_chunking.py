from app.services.chunking_service import chunk_text

pages = [
    {"page_number": 1, "text": " ".join(["word"] * 1200)},
    {"page_number": 2, "text": ""},
    {"page_number": 3, "text": "This is a short page."},
]
chunks = chunk_text(pages)

print("Total chunks:", len(chunks))

for chunk in chunks:
    print(
        f"Page: {chunk['page_number']}, "
        f"Index: {chunk['chunk_index']}, "
        f"Words: {len(chunk['text'].split())}"
    )

test_words = [f"word{i}" for i in range(1200)]

test_pages = [{"page_number": 1, "text": " ".join(test_words)}]

test_chunks = chunk_text(test_pages)

print("\nOverlap verification:")
print("Last 5 words of chunk 0:", test_chunks[0]["text"].split()[-5:])
print("First 5 words of chunk 1:", test_chunks[1]["text"].split()[:5])

exact_page = [{"page_number": 4, "text": " ".join(["test"] * 500)}]

exact_chunks = chunk_text(exact_page)

print("Exact-size test:", len(exact_chunks))
