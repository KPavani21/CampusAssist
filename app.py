
import streamlit as st
import os
import io
import hashlib
import time
import re

from pypdf import PdfReader
from dotenv import load_dotenv

from services.rag_service import (
    process_documents,
    retrieve_relevant_chunks
)

from services.answer_service import generate_answer_with_sources


# 1. Environment configuration
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")


# 2. Page configuration
st.set_page_config(
    page_title="CampusAssist",
    page_icon="🎓",
    layout="wide"
)

st.title("CampusAssist 🎓")
st.write("Your AI-powered College Assistant")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()


# 3. Initialize session state
if "rag_index" not in st.session_state:
    st.session_state.rag_index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "document_hash" not in st.session_state:
    st.session_state.document_hash = None

if "document_names" not in st.session_state:
    st.session_state.document_names = []

if "messages" not in st.session_state:
    st.session_state.messages = []


# 4. Multiple PDF Upload
st.header("📄 Upload College Documents")

uploaded_files = st.file_uploader(
    "Choose one or more college PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    st.write(f"**Selected PDFs:** {len(uploaded_files)}")

    for file in uploaded_files:
        st.write(f"📄 {file.name}")

    # 5. Generate document hash
    file_hash = hashlib.sha256()
    file_hash.update(b"source-aware-citations-v2")

    for file in sorted(uploaded_files, key=lambda x: x.name):
        file_hash.update(file.name.encode("utf-8"))
        file_hash.update(file.getvalue())

    current_hash = file_hash.hexdigest()


    # 6. Process PDFs
    if current_hash != st.session_state.document_hash:

        documents = []
        document_names = []

        with st.spinner("Processing all documents... Please wait."):

            try:

                for uploaded_file in uploaded_files:

                    pdf_reader = PdfReader(
                        io.BytesIO(uploaded_file.getvalue())
                    )

                    extracted_pages = []

                    for page_number, page in enumerate(
                        pdf_reader.pages, start=1
                    ):

                        try:
                            page_text = page.extract_text(
                                extraction_mode="layout"
                            )
                        except TypeError:
                            page_text = page.extract_text()

                        if page_text and page_text.strip():

                            extracted_pages.append(
                                f"\n--- Page {page_number} ---\n"
                                f"{page_text.strip()}"
                            )

                    extracted_text = "\n\n".join(extracted_pages)

                    if extracted_text.strip():

                        documents.append({
                            "name": uploaded_file.name,
                            "text": extracted_text
                        })

                        document_names.append(uploaded_file.name)

                    else:

                        st.warning(
                            f"No readable text found in {uploaded_file.name}"
                        )

                if not documents:
                    st.error("No readable text found in uploaded PDFs.")
                    st.stop()

                index, chunks = process_documents(documents)

                if index is None or not chunks:
                    st.error("Could not process the uploaded documents.")
                    st.stop()

                st.session_state.rag_index = index
                st.session_state.chunks = chunks
                st.session_state.document_hash = current_hash
                st.session_state.document_names = document_names
                st.session_state.messages = []

                st.success("All documents processed successfully! 🎉")

            except Exception as e:

                st.error(f"Error processing documents: {e}")
                st.stop()

    else:

        st.info("Your documents are already processed.")


    # 7. Document Information
    st.divider()
    st.subheader("📖 Uploaded Document Information")

    st.write(
        f"**Total PDFs:** {len(st.session_state.document_names)}"
    )

    st.write(
        f"**Total chunks:** {len(st.session_state.chunks)}"
    )

    with st.expander("View uploaded documents"):

        for name in st.session_state.document_names:
            st.write(f"📄 {name}")


    # 8. Chat Interface
    st.divider()
    st.subheader("💬 Chat with CampusAssist")

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                st.caption("📚 Source references:")

                for source in message["sources"]:

                    st.write(
                        f"📄 **{source['filename']}** — "
                        f"Page {source['page']}"
                    )


    question = st.chat_input(
        "Ask something about your college documents..."
    )


    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)


        with st.chat_message("assistant"):

            with st.spinner(
                "CampusAssist is searching your documents..."
            ):

                try:

                    # 9. Retrieve relevant chunks
                    results = retrieve_relevant_chunks(
                        question,
                        st.session_state.rag_index,
                        st.session_state.chunks
                    )
                    

                    # 10. Generate answer and supporting chunk IDs
                    result = None

                    for attempt in range(3):

                        try:

                            result = generate_answer_with_sources(
                                question,
                                results
                            )

                            break

                        except Exception as e:

                            error_message = str(e)

                            temporary_error = (
                                "503" in error_message
                                or "UNAVAILABLE" in error_message
                            )

                            if temporary_error and attempt < 2:

                                time.sleep(2 ** attempt)

                            else:

                                raise


                    if not result:

                        result = {
                            "answer": (
                                "Sorry, I couldn't generate an answer. "
                                "Please try again."
                            ),
                            "source_ids": []
                        }


                    answer = result["answer"]
                    source_ids = result["source_ids"]


                    # 11. Extract only selected source references
                    sources = []

                    for source_id in source_ids:

                        try:

                            chunk_index = int(
                                source_id[1:]
                            ) - 1

                            chunk = results[chunk_index]

                            source_match = re.search(
                                r"\[SOURCE DOCUMENT:\s*(.*?)\]",
                                chunk
                            )

                            page_match = re.search(
                                r"\[PAGE NUMBER:\s*(.*?)\]",
                                chunk
                            )

                            if source_match:

                                filename = source_match.group(1).strip()

                                page_number = (
                                    page_match.group(1).strip()
                                    if page_match
                                    else "Unknown"
                                )

                                source_info = {
                                    "filename": filename,
                                    "page": page_number
                                }

                                if source_info not in sources:
                                    sources.append(source_info)

                        except (ValueError, IndexError):
                            continue


                    # 12. Display answer
                    st.markdown("### 💡 Answer")
                    st.markdown(answer)


                    # 13. Display supporting source references
                    if sources:

                        st.divider()
                        st.caption("📚 Supporting source references")

                        for source in sources:

                            st.write(
                                f"📄 **{source['filename']}** — "
                                f"Page {source['page']}"
                            )


                    # 14. Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })


                except Exception as e:

                    st.error(f"Error generating answer: {e}")

else:

    st.info(
        "Please upload one or more college PDFs to start chatting."
    )
