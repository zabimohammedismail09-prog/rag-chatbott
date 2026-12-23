# TechZone RAG Chatbot

Ask questions about your PDF or TXT documents and get answers with sources.

## Tech stack
Python, FastAPI, LangChain, Chroma, Google Gemini

## Run locally
1. `python -m venv .venv`
2. `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your Gemini API key
4. `.\.venv\Scripts\python.exe -m uvicorn api:app --reload`
5. Open http://127.0.0.1:8000/docs

## API
- `GET /` health check
- `POST /upload` add a PDF or TXT file
- `POST /predict` ask a question
