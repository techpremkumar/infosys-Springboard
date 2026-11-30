# Infosys Springboard — Internship Journey

A structured collection of my learning, hands-on practice, experiments, and project work during my Infosys Springboard internship journey.

This repository preserves the work I completed and explored across Machine Learning, Generative AI, document processing, and application development. It is intended as a practical learning record that can be revisited, improved, and used as a reference.

## About this repository

The repository contains Jupyter notebooks, Python code, and supporting files grouped around the topics and projects represented in the source code.

### 1. Machine Learning practice

The `infosys Internship/` directory contains notebooks covering:

| Area | Repository material |
|---|---|
| Regression | Linear and Logistic Regression practice |
| Tree-based models | Decision Tree and Random Forest notebook |
| General practice | Introductory practice notebook |
| Model exploration | Exercises and visualizations captured in notebooks |

These notebooks are retained as hands-on learning material. Review the notebook cells for the exact datasets, preprocessing steps, experiments, and outputs.

### 2. Generative AI and RAG

The `infosys Internship/InfosysRAG-main/` directory contains a notebook exploring a retrieval-augmented generation workflow.

The notebook includes work with:
- PDF document loading using LangChain document loaders
- Text splitting with `RecursiveCharacterTextSplitter`
- Embedding generation
- Pinecone vector-store integration
- Google Generative AI / Gemini components

The notebook currently references a YOLOv9 research paper as its document input.

### 3. Medical AI Q&A Bot

The `project infosys/` directory contains a Streamlit application that explores question answering over uploaded medical PDF documents.

**Workflow represented in the code:**

1. Upload PDF documents through the Streamlit interface.
2. Extract document text using PDF loaders.
3. Split the extracted text into smaller chunks.
4. Generate embeddings with Sentence Transformers.
5. Store and retrieve vectors through Pinecone.
6. Use a Gemini model through LangChain to generate a context-based answer.

**Main file:** `project infosys/QueryBot.py`

This is an educational prototype, not a medical device or a substitute for professional medical advice. Generated answers must be independently checked.

### 4. Other repository material

- `infosys Internship/infosys Translation BOt/` — translation-bot notebook.
- `infosys Internship/quick view/` — Chrome extension files for extracting raw text from local DOCX files using Mammoth.js.

## Repository structure

```text
infosys-Springboard/
├── README.md
├── LICENSE
├── infosys Internship/
│   ├── InfosysRAG-main/
│   ├── infosys DT-RF/
│   ├── infosys Pract/
│   ├── infosys Translation BOt/
│   ├── linear and logistic/
│   └── quick view/
└── project infosys/
    ├── QueryBot.py
    └── requirements.txt
```

## Technology explored

**Languages:** Python

**Machine Learning:** scikit-learn, regression models, Decision Tree, Random Forest

**Generative AI / RAG:** LangChain, Google Generative AI (Gemini), embeddings, Pinecone

**Document processing:** PyPDF, PDF loaders, text splitting

**Application development:** Streamlit

**Notebook environment:** Jupyter Notebook

## Run the Medical AI Q&A Bot

The following steps apply to the Streamlit application in `project infosys/`.

### Prerequisites

- Python installed
- A Pinecone account and index
- A Google AI API key
- The required Python packages

### Setup

```bash
git clone https://github.com/techpremkumar/infosys-Springboard.git
cd infosys-Springboard
cd "project infosys"

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Copy the supplied configuration template and add your own credentials:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

Edit the new `.env` file:

```env
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENV=your_pinecone_region
PINECONE_INDEX_NAME=your_index_name
GEMINI_API_KEY=your_google_ai_api_key
```

The same environment-variable template is included beside the RAG notebook in `infosys Internship/InfosysRAG-main/`.

Do not commit `.env` or real credentials. Configure the Pinecone index with the embedding dimension expected by the selected embedding model.

Run:

```bash
streamlit run QueryBot.py
```

> Dependency versions and external model APIs can change. The instructions describe the current source layout; a clean environment setup and end-to-end run have not been verified as part of this README update.

## Important security note

API credentials must be stored in environment variables or a secrets manager, never in notebooks or source files. If a credential was ever committed to this repository, revoke or rotate it with its provider. Removing it from the latest file alone does not invalidate an exposed key or remove it from Git history.

## Learning journey

This repository is a record of practical exploration: starting with machine-learning exercises, moving into document processing and retrieval, and experimenting with Generative AI applications.

I will continue refining the notebooks, documenting experiments, improving code quality, and adding verified outcomes as the work evolves.

## Author

**Premkumar V**

B.Tech — Artificial Intelligence and Data Science

- GitHub: [@techpremkumar](https://github.com/techpremkumar)
- Repository: [infosys-Springboard](https://github.com/techpremkumar/infosys-Springboard)

---

*This repository documents personal learning and implementation work. Project descriptions are based on the files currently present in the repository; they do not imply official endorsement or certification by Infosys.*
