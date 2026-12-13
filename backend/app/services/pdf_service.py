import pymupdf


def extract_text_from_pdf(file_path: str):
    # Read and close the OS file handle before PyMuPDF parses the stream. This
    # lets callers remove malformed uploads immediately, including on Windows.
    with open(file_path, "rb") as pdf_file:
        pdf_bytes = pdf_file.read()

    extracted_pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text()
            extracted_pages.append({"page_number": page_number, "text": page_text})

    return extracted_pages
