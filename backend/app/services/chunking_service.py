def chunk_text(pages, chunk_size=500, overlap=50):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0:
        raise ValueError("overlap must be non-negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        page_number = page["page_number"]
        words = page["text"].split()

        if not words:
            continue

        start = 0
        chunk_index = 0
        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_content = " ".join(chunk_words)

            # 1. Store the chunk
            chunks.append(
                {
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_content,
                }
            )
            chunk_index += 1

            if end >= len(words):
                break

            # 2. Move forward
            start += step

    return chunks
