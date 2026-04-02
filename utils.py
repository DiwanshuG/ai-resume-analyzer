import PyPDF2

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    page_texts = []
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            page_texts.append(extracted.strip())

    # Join only non-empty page text so output never includes None values.
    return "\n".join(part for part in page_texts if part)