
import re
import numpy as np

from utils.text_splitter import split_text
from services.embedding_service import create_embeddings, model
from services.vector_store import (
    create_vector_store,
    search_similar_chunks
)


# --------------------------------------------------
# 1. PROCESS MULTIPLE DOCUMENTS
# --------------------------------------------------

def process_documents(documents):

    all_chunks = []

    for document in documents:

        filename = document["name"]
        extracted_text = document["text"]

        pages = re.split(
            r"--- Page (\d+) ---",
            extracted_text
        )

        if len(pages) > 1:

            for i in range(1, len(pages), 2):

                page_number = pages[i]
                page_text = pages[i + 1].strip()

                if not page_text:
                    continue

                chunks = split_text(page_text)

                for chunk in chunks:

                    tagged_chunk = (
                        f"[SOURCE DOCUMENT: {filename}]\n"
                        f"[PAGE NUMBER: {page_number}]\n"
                        f"{chunk}"
                    )

                    all_chunks.append(tagged_chunk)

        else:

            chunks = split_text(extracted_text)

            for chunk in chunks:

                tagged_chunk = (
                    f"[SOURCE DOCUMENT: {filename}]\n"
                    f"[PAGE NUMBER: Unknown]\n"
                    f"{chunk}"
                )

                all_chunks.append(tagged_chunk)

    if not all_chunks:
        return None, []

    embeddings = create_embeddings(all_chunks)
    index = create_vector_store(embeddings)

    return index, all_chunks


# --------------------------------------------------
# 2. PROCESS SINGLE DOCUMENT
# --------------------------------------------------

def process_document(extracted_text):

    documents = [
        {
            "name": "Uploaded Document",
            "text": extracted_text
        }
    ]

    return process_documents(documents)


# --------------------------------------------------
# 3. TEXT TOKENIZATION
# --------------------------------------------------

def tokenize(text):

    return set(
        re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    )


# --------------------------------------------------
# 4. REMOVE UNIMPORTANT WORDS
# --------------------------------------------------

STOP_WORDS = {
    "the", "is", "are", "was", "were",
    "a", "an", "of", "in", "on", "at",
    "to", "for", "and", "or", "who",
    "what", "when", "where", "which",
    "how", "did", "does", "do", "according",
    "from", "with", "by", "about", "tell",
    "me", "please", "mentioned", "given",
    "document", "documents", "uploaded",
    "information", "available", "explain",
    "find", "give", "show", "can", "you",
    "both", "this", "that", "it", "its"
}


# --------------------------------------------------
# 5. QUESTION TYPE DETECTION
# --------------------------------------------------

def is_comparison_question(question):

    question = question.lower()

    comparison_words = [
        "compare",
        "comparison",
        "both",
        "difference",
        "differences",
        "versus",
        " vs ",
        "similarities"
    ]

    return any(
        word in question
        for word in comparison_words
    )


# --------------------------------------------------
# 6. QUERY EXPANSION
# --------------------------------------------------

def expand_question(question):

    question_lower = question.lower()

    expanded_terms = []

    # Page count related questions
    if any(word in question_lower for word in [
        "how many pages",
        "page count",
        "number of pages",
        "pages should",
        "length of report"
    ]):

        expanded_terms.extend([
            "minimum pages",
            "maximum pages",
            "50 pages",
            "100 pages",
            "project thesis length"
        ])

    # Date related questions
    if any(word in question_lower for word in [
        "date",
        "when",
        "conducted",
        "held",
        "scheduled"
    ]):

        expanded_terms.extend([
            "event dates",
            "day month year",
            "March 2025",
            "schedule"
        ])

    # Time related questions
    if any(word in question_lower for word in [
        "time",
        "start",
        "timing",
        "when does"
    ]):

        expanded_terms.extend([
            "time",
            "A.M.",
            "P.M.",
            "onwards",
            "performance timing"
        ])

    # Location related questions
    if any(word in question_lower for word in [
        "where",
        "location",
        "venue",
        "organized"
    ]):

        expanded_terms.extend([
            "venue",
            "New Seminar Hall",
            "address",
            "location"
        ])

    # Guest or performer related questions
    if any(word in question_lower for word in [
        "who",
        "guest",
        "performer",
        "performed",
        "chief guest",
        "guest of honor"
    ]):

        expanded_terms.extend([
            "name",
            "guest",
            "DJ",
            "performer",
            "chief guest"
        ])

    return question + " " + " ".join(expanded_terms)


# --------------------------------------------------
# 7. DOCUMENT SOURCE EXTRACTION
# --------------------------------------------------

def get_document_name(chunk):

    match = re.search(
        r"\[SOURCE DOCUMENT:\s*(.*?)\]",
        chunk
    )

    if match:
        return match.group(1).strip()

    return "Unknown"


# --------------------------------------------------
# 8. NORMAL QUESTION RETRIEVAL
# --------------------------------------------------

def retrieve_normal_chunks(question, index, chunks):

    expanded_question = expand_question(question)

    query_embedding = model.encode(
        [expanded_question]
    )[0]

    candidate_count = min(12, len(chunks))

    candidates = search_similar_chunks(
        index,
        query_embedding,
        chunks,
        top_k=candidate_count
    )

    question_words = tokenize(expanded_question)
    question_words -= STOP_WORDS

    scored_chunks = []

    for chunk in candidates:

        chunk_words = tokenize(chunk)

        matching_words = question_words.intersection(
            chunk_words
        )

        keyword_score = len(matching_words)

        # Give extra importance to exact keyword matches
        score = keyword_score

        scored_chunks.append(
            (score, chunk)
        )

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected_chunks = []

    for score, chunk in scored_chunks:

        if chunk not in selected_chunks:
            selected_chunks.append(chunk)

        if len(selected_chunks) >= 4:
            break

    return selected_chunks


# --------------------------------------------------
# 9. COMPARISON RETRIEVAL
# --------------------------------------------------

def retrieve_comparison_chunks(question, chunks):

    documents = {}

    for chunk in chunks:

        filename = get_document_name(chunk)

        documents.setdefault(
            filename,
            []
        ).append(chunk)

    if not documents:
        return []

    expanded_question = expand_question(question)

    query_embedding = model.encode(
        [expanded_question],
        normalize_embeddings=True
    )[0]

    selected_chunks = []

    # For small collections, inspect every chunk.
    # This helps identify when a document does not
    # contain information about the requested topic.
    if len(chunks) <= 40:
        return chunks.copy()

    # For larger collections, retrieve relevant chunks
    # separately from every document.
    for filename, document_chunks in documents.items():

        document_embeddings = model.encode(
            document_chunks,
            normalize_embeddings=True
        )

        similarities = np.dot(
            document_embeddings,
            query_embedding
        )

        top_indices = np.argsort(
            similarities
        )[::-1][:4]

        for idx in top_indices:

            selected_chunks.append(
                document_chunks[int(idx)]
            )

    return selected_chunks


# --------------------------------------------------
# 10. MAIN RETRIEVAL FUNCTION
# --------------------------------------------------

def retrieve_relevant_chunks(question, index, chunks):

    if index is None or not chunks:
        return []

    question = question.strip()

    if not question:
        return []

    # Comparison questions
    if is_comparison_question(question):

        return retrieve_comparison_chunks(
            question,
            chunks
        )

    # Normal questions
    return retrieve_normal_chunks(
        question,
        index,
        chunks
    )
