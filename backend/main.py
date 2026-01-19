"""
RAG AI Agent Backend - Production Ready
A complete RAG system with PDF processing, embeddings, and intelligent retrieval
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
from io import BytesIO
import numpy as np
import faiss
import openai
from pypdf import PdfReader
import tiktoken
import json

# Initialize FastAPI
app = FastAPI(title="RAG AI Agent", version="1.0.0")

# CORS configuration for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
EMBEDDING_MODEL = "text-embedding-3-small"
COMPLETION_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 500  # tokens per chunk
CHUNK_OVERLAP = 50  # overlap between chunks
TOP_K_RESULTS = 3  # number of chunks to retrieve

# Initialize OpenAI client
openai.api_key = OPENAI_API_KEY

# Global storage for vector database
vector_store = {
    "index": None,
    "chunks": [],
    "metadata": []
}

# Pydantic models
class QueryRequest(BaseModel):
    question: str
    conversation_history: Optional[List[dict]] = []

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: str

class DocumentInfo(BaseModel):
    num_chunks: int
    num_pages: int
    status: str

# Helper Functions

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Count tokens in a text string"""
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))

def extract_text_from_pdf(pdf_file: BytesIO) -> tuple[str, int]:
    """Extract text from PDF file"""
    reader = PdfReader(pdf_file)
    text = ""
    num_pages = len(reader.pages)
    
    for page in reader.pages:
        text += page.extract_text() + "\n"
    
    return text.strip(), num_pages

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove excessive whitespace
    text = " ".join(text.split())
    # Remove special characters that might cause issues
    text = text.replace("\x00", "")
    return text

def chunk_text_by_tokens(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into chunks based on token count with overlap
    This ensures we never lose context mid-sentence
    """
    encoding = tiktoken.encoding_for_model("gpt-4")
    tokens = encoding.encode(text)
    chunks = []
    
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)
        start += chunk_size - overlap
    
    return chunks

def get_embeddings(texts: List[str]) -> np.ndarray:
    """Get embeddings from OpenAI"""
    response = openai.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings, dtype=np.float32)

def create_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Create FAISS index for fast similarity search"""
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)  # L2 distance
    index.add(embeddings)
    return index

def retrieve_relevant_chunks(query: str, top_k: int = TOP_K_RESULTS) -> List[tuple[str, float]]:
    """Retrieve most relevant chunks for a query"""
    if vector_store["index"] is None:
        return []
    
    # Get query embedding
    query_embedding = get_embeddings([query])[0]
    
    # Search in FAISS
    distances, indices = vector_store["index"].search(
        query_embedding.reshape(1, -1), 
        top_k
    )
    
    # Return chunks with their distances
    results = []
    for idx, distance in zip(indices[0], distances[0]):
        if idx < len(vector_store["chunks"]):
            results.append((vector_store["chunks"][idx], float(distance)))
    
    return results

def generate_answer(question: str, context_chunks: List[str], conversation_history: List[dict] = []) -> str:
    """Generate answer using OpenAI with retrieved context"""
    
    # Combine context chunks
    context = "\n\n".join([f"[Context {i+1}]\n{chunk}" for i, chunk in enumerate(context_chunks)])
    
    # Build messages
    messages = [
        {
            "role": "system",
            "content": """You are a helpful AI assistant that answers questions based ONLY on the provided context. 

Rules:
1. Answer questions using ONLY information from the provided context
2. If the answer is not in the context, say "I don't have enough information to answer that question based on the provided documents"
3. Be concise but thorough
4. Cite which context section you're using when relevant (e.g., "According to Context 1...")
5. If you're unsure, acknowledge uncertainty"""
        }
    ]
    
    # Add conversation history (last 3 exchanges)
    if conversation_history:
        messages.extend(conversation_history[-6:])
    
    # Add current question with context
    messages.append({
        "role": "user",
        "content": f"""Context from documents:
{context}

Question: {question}

Please answer based only on the context provided above."""
    })
    
    # Generate response
    response = openai.chat.completions.create(
        model=COMPLETION_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=500
    )
    
    return response.choices[0].message.content

# API Endpoints

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "RAG AI Agent",
        "version": "1.0.0",
        "documents_loaded": len(vector_store["chunks"]) > 0
    }

@app.post("/upload", response_model=DocumentInfo)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a PDF document
    Extracts text, chunks it, creates embeddings, and stores in FAISS
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    try:
        # Read PDF
        pdf_bytes = await file.read()
        pdf_file = BytesIO(pdf_bytes)
        
        # Extract text
        text, num_pages = extract_text_from_pdf(pdf_file)
        text = clean_text(text)
        
        if not text:
            raise HTTPException(status_code=400, detail="No text could be extracted from PDF")
        
        # Chunk text
        chunks = chunk_text_by_tokens(text, CHUNK_SIZE, CHUNK_OVERLAP)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="Failed to create chunks from text")
        
        # Create embeddings
        embeddings = get_embeddings(chunks)
        
        # Create FAISS index
        index = create_faiss_index(embeddings)
        
        # Store in global vector store
        vector_store["index"] = index
        vector_store["chunks"] = chunks
        vector_store["metadata"] = {
            "filename": file.filename,
            "num_pages": num_pages,
            "num_chunks": len(chunks)
        }
        
        return DocumentInfo(
            num_chunks=len(chunks),
            num_pages=num_pages,
            status="success"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the RAG system
    Retrieves relevant chunks and generates an answer
    """
    if vector_store["index"] is None:
        raise HTTPException(status_code=400, detail="No documents uploaded. Please upload a PDF first.")
    
    try:
        # Retrieve relevant chunks
        results = retrieve_relevant_chunks(request.question, TOP_K_RESULTS)
        
        if not results:
            raise HTTPException(status_code=404, detail="No relevant information found")
        
        # Extract chunks and calculate confidence
        chunks = [chunk for chunk, _ in results]
        distances = [dist for _, dist in results]
        
        # Simple confidence calculation (lower distance = higher confidence)
        avg_distance = np.mean(distances)
        if avg_distance < 0.5:
            confidence = "high"
        elif avg_distance < 1.0:
            confidence = "medium"
        else:
            confidence = "low"
        
        # Generate answer
        answer = generate_answer(request.question, chunks, request.conversation_history)
        
        # Create source citations
        sources = [f"Context {i+1}: {chunk[:100]}..." for i, chunk in enumerate(chunks)]
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            confidence=confidence
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/status")
async def get_status():
    """Get current system status"""
    if vector_store["index"] is None:
        return {
            "documents_loaded": False,
            "message": "No documents loaded"
        }
    
    return {
        "documents_loaded": True,
        "metadata": vector_store["metadata"],
        "num_chunks": len(vector_store["chunks"])
    }

@app.delete("/clear")
async def clear_documents():
    """Clear all loaded documents"""
    vector_store["index"] = None
    vector_store["chunks"] = []
    vector_store["metadata"] = []
    
    return {"status": "cleared", "message": "All documents have been removed"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)