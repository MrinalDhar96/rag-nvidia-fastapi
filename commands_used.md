# 🚀 RAG Setup with NVIDIA API (FastAPI)

## 📌 Overview

This project demonstrates a **Retrieval-Augmented Generation (RAG)** pipeline using:

* FastAPI
* FAISS (vector search)
* Sentence Transformers (embeddings)
* NVIDIA NIM API (LLM backend)

---

## ⚙️ Prerequisites

* Python 3.10 / 3.11
* Conda installed
* NVIDIA API Key from https://build.nvidia.com/

---

## 🧠 Setup Instructions

### ✅ Step 1: Activate Environment

```bash
conda activate llm-stack
```

---

### 🔐 Step 2: Add API Key

Create a `.env` file in your project root:

```text
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxx
```

---

### 🚀 Step 3: Run Server

```bash
uvicorn main:app --reload
```

---

### 🌐 Step 4: Test API

Open in browser:

```text
http://127.0.0.1:8000/rag?q=What is Nemotron?
```

---

## 📁 Customize Knowledge Base

Edit `data.txt` to change the knowledge used by RAG:

```text
NVIDIA Nemotron 3 Super is a 120B parameter model.
It uses Mixture-of-Experts architecture.
```

---

## 🧠 How it Works

```text
User Query → FAISS Retriever → Context → NVIDIA LLM → Response
```

---

## 🔥 Features

* ✅ Local vector search (FAISS)
* ✅ Context-aware responses (RAG)
* ✅ NVIDIA LLM integration
* ✅ FastAPI backend

---

## ⚠️ Common Issues

| Issue              | Fix                      |
| ------------------ | ------------------------ |
| 401 Unauthorized   | Check API key in `.env`  |
| Server not running | Ensure `uvicorn` started |
| Empty response     | Check `data.txt` content |

---

## 🚀 Future Improvements

* PDF ingestion
* Chunking for large docs
* Streaming responses
* Chat UI

---

## 💡 Note

This setup uses NVIDIA APIs, which are powered internally by:

* Triton Inference Server
* TensorRT-LLM

---

## 👨‍💻 Author

Built as part of learning NVIDIA Nemotron & LLM infrastructure 🚀