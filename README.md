# 🚀 RAG AI Agent

Production-ready RAG (Retrieval-Augmented Generation) AI Agent with FastAPI backend and React frontend.

## 🎯 Features

- ✅ PDF document processing and intelligent chunking
- ✅ OpenAI embeddings for semantic search
- ✅ FAISS vector database for fast retrieval
- ✅ Context-aware answer generation
- ✅ Beautiful React chat interface
- ✅ No hallucinations - answers only from your documents

## 🚀 Quick Start

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Add your OpenAI API key to .env file
python main.py
```

Backend runs at: `http://localhost:8000`

### Frontend Setup
```bash
cd frontend
npm install
npm start
```

Frontend runs at: `http://localhost:3000`

### VS Code

Press `Ctrl+Shift+P` → "Tasks: Run Build Task" to start both servers at once!

Or press `F5` to start with debugging enabled.

## 📖 How to Use

1. Click the chat button in the bottom right
2. Upload a PDF document
3. Ask questions about your document
4. Get accurate, grounded answers!

## 🛠️ Tech Stack

**Backend:**
- FastAPI
- OpenAI (embeddings & GPT-4o-mini)
- FAISS
- pypdf

**Frontend:**
- React
- Lucide React (icons)
- Modern CSS with gradients

## 📝 License

MIT License - feel free to use in your projects!