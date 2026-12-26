# CampusAssist – General-Purpose AI Document Assistant

CampusAssist is an AI-powered document assistant that enables users to upload multiple PDF documents, ask questions in natural language, and receive context-aware answers using Retrieval-Augmented Generation (RAG).

It combines semantic search and Google Gemini to make document understanding and information retrieval easier.

## Features

- **Multi-PDF Upload:** Upload and process multiple PDF documents.
- **AI-Powered Question Answering:** Ask questions about uploaded documents.
- **Semantic Search:** Retrieve relevant content using Sentence Transformers and FAISS.
- **Multi-Document Comparison:** Compare information across multiple documents.
- **Context-Aware Responses:** Generate answers using retrieved document content.
- **Conversation History:** Maintain chat history during a session.
- **Source-Aware Retrieval:** Track document names and page information associated with retrieved content.

## Technology Stack

- Python
- Streamlit
- Google Gemini API
- Retrieval-Augmented Generation (RAG)
- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS
- PyPDF
- LangChain Text Splitters

## How It Works

1. Upload one or more PDF documents.
2. Extract text from the uploaded documents.
3. Split extracted text into smaller chunks.
4. Generate embeddings using Sentence Transformers.
5. Store and retrieve relevant chunks using FAISS.
6. Send retrieved context to Google Gemini.
7. Generate answers based on the uploaded documents.

## Project Structure

```text
CampusAssist/
├── app.py
├── app/
├── services/
│   ├── answer_service.py
│   ├── embedding_service.py
│   ├── rag_service.py
│   └── vector_store.py
├── utils/
│   └── text_splitter.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/KPavani21/CampusAssist.git
cd CampusAssist
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API key

Create a `.env` file in the project root and add:

```env
GOOGLE_API_KEY=your_api_key_here
```

Replace the placeholder with your own API key. Never commit your actual API key to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

## Potential Use Cases

- Corporate policies and internal documentation
- Academic materials and examination guidelines
- Research papers and technical documents
- Business reports and manuals
- Product documentation and FAQs

## Future Enhancements

- Support for additional document formats
- Improved retrieval accuracy
- More reliable source citations
- User authentication and document management
- Cloud deployment

## Author

**Kornipati Pavani**

GitHub: [KPavani21](https://github.com/KPavani21)

---

*CampusAssist – Making document understanding easier with AI.*