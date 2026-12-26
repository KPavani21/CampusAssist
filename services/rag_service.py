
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

    documents = [{
        "name": "Uploaded Document",
        "text": extracted_text
    }]

    return process_documents(documents)


# --------------------------------------------------
# 3. TEXT TOKENIZATION
# --------------------------------------------------

def tokenize(text):

    return set(
        re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    )


# --------------------------------------------------
# 4. STOP WORDS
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
    "both", "this", "that", "it", "its",
    "their", "they", "them", "there"
}


# --------------------------------------------------
# 5. QUESTION TYPE DETECTION
# --------------------------------------------------

def is_comparison_question(question):

    question_lower = question.lower()

    comparison_patterns = [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bdifferences?\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"\bsimilarities\b",
        r"\bcommon\b",
        r"\bin both\b",
        r"\bbetween\b"
    ]

    return any(
        re.search(pattern, question_lower)
        for pattern in comparison_patterns
    )


# --------------------------------------------------
# 6. QUERY EXPANSION
# --------------------------------------------------

def expand_question(question):

    question_lower = question.lower()

    expanded_terms = []

    if any(word in question_lower for word in [
        "page count", "how many pages",
        "number of pages", "minimum pages",
        "maximum pages", "length of report"
    ]):

        expanded_terms.extend([
            "minimum pages",
            "maximum pages",
            "total number of pages",
            "document length"
        ])

    if any(word in question_lower for word in [
        "date", "when", "conducted",
        "held", "scheduled"
    ]):

        expanded_terms.extend([
            "event date",
            "day month year",
            "schedule",
            "date and time"
        ])

    if any(word in question_lower for word in [
        "time", "start", "timing",
        "when does"
    ]):

        expanded_terms.extend([
            "start time",
            "end time",
            "AM PM",
            "timing"
        ])

    if any(word in question_lower for word in [
        "where", "location", "venue",
        "organized"
    ]):

        expanded_terms.extend([
            "venue",
            "address",
            "location",
            "place of event"
        ])

    if any(word in question_lower for word in [
        "who", "guest", "performer",
        "performed", "chief guest"
    ]):

        expanded_terms.extend([
            "person name",
            "guest",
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
# 8. HYBRID RETRIEVAL SCORING
# --------------------------------------------------

def calculate_keyword_score(question, chunk):

    question_words = tokenize(question) - STOP_WORDS
    chunk_words = tokenize(chunk)

    if not question_words:
        return 0.0

    matching_words = question_words.intersection(chunk_words)

    return len(matching_words) / len(question_words)


def retrieve_normal_chunks(question, index, chunks):

    expanded_question = expand_question(question)

    query_embedding = model.encode(
        [expanded_question]
    )[0]

    candidate_count = min(20, len(chunks))

    candidates = search_similar_chunks(
        index,
        query_embedding,
        chunks,
        top_k=candidate_count
    )

    if not candidates:
        return []

    candidate_embeddings = model.encode(
        candidates,
        normalize_embeddings=True
    )
    normalized_query = model.encode(
        [expanded_question],
        normalize_embeddings=True
    )[0]

    semantic_scores = np.dot(
        candidate_embeddings,
        normalized_query
    )

    scored_chunks = []

    for chunk, semantic_score in zip(
        candidates,
        semantic_scores
    ):

        keyword_score = calculate_keyword_score(
            question,
            chunk
        )

        combined_score = (
            0.75 * float(semantic_score)
            + 0.25 * keyword_score
        )

        scored_chunks.append(
            (combined_score, chunk)
        )

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected_chunks = []
    seen_chunks = set()

    for score, chunk in scored_chunks:

        if chunk in seen_chunks:
            continue

        if score <= 0:
            continue

        selected_chunks.append(chunk)
        seen_chunks.add(chunk)

        if len(selected_chunks) >= 5:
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

    # Retrieve relevant evidence separately
    # from every uploaded document.

    for filename, document_chunks in documents.items():

        document_embeddings = model.encode(
            document_chunks,
            normalize_embeddings=True
        )

        semantic_scores = np.dot(
            document_embeddings,
            query_embedding
        )

        scored_chunks = []

        for chunk, semantic_score in zip(
            document_chunks,
            semantic_scores
        ):

            keyword_score = calculate_keyword_score(
                question,
                chunk
            )

            combined_score = (
                0.75 * float(semantic_score)
                + 0.25 * keyword_score
            )

            scored_chunks.append(
                (combined_score, chunk)
            )

        scored_chunks.sort(
            key=lambda item: item[0],
            reverse=True
        )

        selected_count = 0

        for score, chunk in scored_chunks:

            
            selected_chunks.append(chunk)
            selected_count += 1

            if selected_count >= 4:
                break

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

    if is_comparison_question(question):

        return retrieve_comparison_chunks(
            question,
            chunks
        )

    return retrieve_normal_chunks(
        question,
        index,
        chunks
    )                                                                           
