# 📚 Iterative Research Paper Companion & Scopus-Targeted Roadmap Generator

> An intelligent **Agentic RAG** system that acts as an automated academic researcher and strict Q1 Scopus peer reviewer — iteratively retrieving papers, drafting literature reviews, identifying research gaps, and self-refining until the output meets high academic standards.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3C3C?logo=chainlink&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.4+-FF6B35)
![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-8B5CF6)
![Next.js](https://img.shields.io/badge/Next.js-14-000000?logo=nextdotjs&logoColor=white)
![Tailwind](https://img.shields.io/badge/Tailwind_CSS-3.4-06B6D4?logo=tailwindcss&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📖 Table of Contents

- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [How LangChain, LangGraph & LangSmith Are Used](#-how-langchain-langgraph--langsmith-are-used)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Running the Application](#-running-the-application)
- [API Reference](#-api-reference)
- [LangSmith Dashboard](#-langsmith-dashboard)
- [License](#-license)

---

## ✨ Key Features

- **Iterative Self-Refinement Loop** — The system drafts, critiques, and refines automatically (up to 3 iterations) until a quality threshold is met.
- **Scopus-Level Peer Review** — An AI critic evaluates every draft against Q1 Scopus indexing criteria: novelty, methodology, citation strength, writing quality, and publication readiness.
- **Semantic Paper Retrieval** — FAISS-backed vector store enables fast similarity search over academic paper abstracts.
- **Structured LLM Output** — The evaluator uses LangChain's `with_structured_output` to guarantee clean, parseable JSON scores.
- **Full Observability** — Every LLM call, retrieval, and graph transition is traced end-to-end in LangSmith.
- **Premium Dark-Themed Dashboard** — Next.js frontend with a live LangGraph state tracker, animated score rings, and glass-morphism UI.

---

## 🏗 System Architecture

The core of the system is a **LangGraph StateGraph** that manages a cyclical agentic workflow:

```mermaid
flowchart TD
    START(["🟢 START"]) --> GEN["📄 Node 1: Generator\n(Retrieve Papers + Draft Review)"]
    GEN --> EVAL["🔍 Node 2: Evaluator\n(Scopus Peer Reviewer)"]
    EVAL --> ROUTER{"Score ≥ 8\nOR loops ≥ 3?"}
    ROUTER -- "❌ No → Refine" --> GEN
    ROUTER -- "✅ Yes → Finalise" --> DONE(["🔴 END"])

    style START fill:#10B981,stroke:#065F46,color:#fff
    style GEN fill:#3B82F6,stroke:#1E3A8A,color:#fff
    style EVAL fill:#F59E0B,stroke:#92400E,color:#fff
    style ROUTER fill:#8B5CF6,stroke:#5B21B6,color:#fff
    style DONE fill:#6B7280,stroke:#374151,color:#fff
```

### Detailed Workflow

| Step | Component | What Happens |
|------|-----------|-------------|
| **1** | **Generator Node** | Queries the FAISS vector store for the top-5 most relevant papers. Formats them into context and invokes the Generator LangChain chain to produce a formal literature review with a dedicated research gap section and target roadmap. On refinement loops, the previous critique is injected so the LLM addresses specific reviewer feedback. |
| **2** | **Evaluator Node** | The current draft is fed into the Evaluator chain, which uses `with_structured_output(EvaluationResult, method="json_mode")` to return a clean JSON object containing a `score` (1-10) and `critique` (detailed feedback). |
| **3** | **Conditional Router** | Inspects the score and loop count. If `score ≥ 8` → route to END (paper is Scopus-ready). If `loop_count ≥ 3` → route to END (max iterations reached, return best effort). Otherwise → route back to the Generator for another refinement cycle. |

---

## 🔗 How LangChain, LangGraph & LangSmith Are Used

### 🦜 LangChain — The Foundation Layer

LangChain provides all core abstractions for LLM interaction and retrieval:

| Abstraction | Usage |
|-------------|-------|
| **`ChatOpenAI`** | Connects to the NVIDIA API Catalog (`nvidia/llama-3.3-nemotron-super-49b-v1.5`) using the OpenAI-compatible client with a custom `base_url`. |
| **`ChatPromptTemplate`** | Structures system/human messages for both the Generator (formal academic prompt with retrieved context + critique feedback) and the Evaluator (strict Scopus peer-review rubric). |
| **LCEL Chains** | Declarative composition using the pipe operator: `prompt \| llm \| parser`. The Generator chain uses `StrOutputParser` for free-form academic text. The Evaluator chain uses `with_structured_output` to force clean JSON. |
| **`FAISS` + `FakeEmbeddings`** | In-memory vector store seeded with 5 dense academic paper abstracts. `FakeEmbeddings` makes the store fully self-contained — no external embedding API required. |
| **Retriever Interface** | `vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})` provides a standard LangChain retriever that the Generator node queries on every iteration. |

**Key files:** `backend/app/chains.py`, `backend/app/vector_store.py`

### 🕸 LangGraph — The Orchestration Engine

LangGraph manages the **stateful, cyclic** agentic workflow — something that is **impossible** with vanilla LangChain:

| Concept | Implementation |
|---------|---------------|
| **`StateGraph`** | Defines a typed graph over `ResearchState` (a `TypedDict` tracking `topic`, `focus`, `current_draft`, `score`, `critique`, `references`, `loop_count`). |
| **Nodes** | Two pure functions — `generate` (retrieval + drafting) and `evaluate` (scoring + critique) — registered as graph nodes. Each receives the current state and returns a partial update dict. |
| **Edges** | `generate → evaluate` (always). `evaluate → ?` (conditional). |
| **Conditional Routing** | `should_continue()` inspects `state["score"]` and `state["loop_count"]` to route back to `generate` (refine) or to `END` (finalise). This creates the **feedback loop** that distinguishes agentic systems from simple chains. |
| **Compilation** | `graph.compile()` produces a runnable object that can be invoked with an initial state dict and returns the final state after all iterations complete. |

**Key file:** `backend/app/graph.py`

### 🔭 LangSmith — The Observability Layer

LangSmith provides **full telemetry** for every run of the system:

| Feature | How It Works |
|---------|-------------|
| **Automatic Tracing** | Environment variables (`LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`) are injected at server startup via `init_environment()`. Every LangChain chain invocation and LangGraph state transition is automatically captured. |
| **Project Grouping** | All traces are collected under the `research-companion` project in the LangSmith dashboard, providing a single pane of glass for debugging. |
| **Iteration Visibility** | Each loop iteration appears as a distinct branch in the trace tree. You can see exactly how the draft evolved over each refinement cycle, what critique was given, and how the score changed. |
| **Token & Latency Metrics** | Every LLM call logs input/output tokens and response latency, enabling cost analysis and performance optimisation. |

**Key file:** `backend/app/config.py` → `init_environment()`

---

## 🛠 Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Backend** | Python 3.11+, FastAPI | Async REST API server |
| **LLM** | NVIDIA API Catalog (`nvidia/llama-3.3-nemotron-super-49b-v1.5`) | Text generation via OpenAI-compatible endpoint |
| **Orchestration** | LangChain 0.3, LCEL | Prompt templates, chains, retrieval |
| **Workflow** | LangGraph 0.4 | Stateful cyclic agent graph |
| **Observability** | LangSmith | End-to-end tracing & debugging |
| **Vector Store** | FAISS (faiss-cpu) | In-memory similarity search |
| **Frontend** | Next.js 14, React 18, Tailwind CSS 3.4 | Premium dark-themed dashboard |

---

## 📁 Project Structure

```
├── backend/
│   ├── requirements.txt          # Python dependencies
│   ├── .env.example              # Environment variable template
│   └── app/
│       ├── __init__.py           # Package metadata
│       ├── config.py             # Settings + LangSmith init
│       ├── schemas.py            # Pydantic models + TypedDict state
│       ├── vector_store.py       # FAISS mock store (5 papers)
│       ├── chains.py             # Generator + Evaluator LCEL chains
│       ├── graph.py              # LangGraph StateGraph definition
│       └── main.py               # FastAPI server + endpoints
│
├── frontend/
│   ├── package.json              # Node.js dependencies
│   ├── next.config.mjs           # Next.js configuration
│   ├── tailwind.config.ts        # Tailwind CSS theme
│   ├── postcss.config.mjs        # PostCSS plugins
│   ├── tsconfig.json             # TypeScript configuration
│   └── src/
│       └── app/
│           ├── layout.tsx        # Root layout (fonts, metadata)
│           ├── globals.css       # Global styles + Tailwind
│           └── page.tsx          # Dashboard client component
│
├── .gitignore
└── README.md
```

---

## 🚀 Panduan Instalasi & Cara Menjalankan Project (Installation & Run Guide)

Panduan ini ditargetkan untuk lingkungan **Windows** (menggunakan PowerShell atau Command Prompt) dan **macOS/Linux**.

### 📋 Prasyarat (Prerequisites)
Pastikan Anda sudah menginstal:
* **Python 3.10+** (Gunakan perintah `python --version` untuk mengecek)
* **Node.js 18+** (Gunakan perintah `node -v` untuk mengecek)
* **NVIDIA API Key** (Dapatkan dari [NVIDIA Build](https://build.nvidia.com/))
* **LangSmith API Key** (Opsional untuk tracing, daftar gratis di [LangSmith](https://smith.langchain.com/))

---

### 🔌 Langkah 1: Setup Backend

1. Buka terminal atau PowerShell di direktori root project.
2. Masuk ke folder `backend`:
   ```bash
   cd backend
   ```
3. Aktifkan virtual environment yang sudah ada (`venv`):
   * **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   * **Windows (CMD)**:
     ```cmd
     .\venv\Scripts\activate
     ```
   * **macOS / Linux**:
     ```bash
     source venv/bin/activate
     ```
4. Instal dependensi Python:
   ```bash
   pip install -r requirements.txt
   ```
5. Salin file `.env` (jika belum ada) dan sesuaikan API Key Anda:
   * **Windows**:
     ```powershell
     copy .env.example .env
     ```
   * **macOS / Linux**:
     ```bash
     cp .env.example .env
     ```
   * Buka file `.env` di text editor, lalu masukkan kunci API Anda:
     ```env
     NVIDIA_API_KEY=nvapi-your-real-key-here
     LANGSMITH_API_KEY=lsv2_pt_your-real-key-here
     ```

---

### 🎨 Langkah 2: Setup Frontend

1. Buka terminal baru (atau kembali ke root project terlebih dahulu jika menggunakan terminal yang sama, lalu nonaktifkan venv dengan mengetik `deactivate`).
2. Masuk ke folder `frontend`:
   ```bash
   cd frontend
   ```
3. Instal dependensi Node.js:
   ```bash
   npm install
   ```

---

### ▶️ Langkah 3: Menjalankan Aplikasi (Running the Application)

Untuk menjalankan seluruh aplikasi secara lokal, Anda perlu menjalankan backend dan frontend secara bersamaan di terminal terpisah.

#### 🖥️ Terminal 1: Jalankan Backend (Port 8000)
1. Masuk ke folder `backend` dan pastikan virtual environment (`venv`) aktif.
2. Jalankan server FastAPI:
   ```bash
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
3. **Verifikasi**: Buka browser di [http://localhost:8000/health](http://localhost:8000/health). Jika muncul `{"status": "ok"}`, backend berjalan dengan baik.
4. **Dokumentasi API (Swagger)**: Dapat diakses di [http://localhost:8000/docs](http://localhost:8000/docs).

#### 🖥️ Terminal 2: Jalankan Frontend (Port 3000)
1. Masuk ke folder `frontend`.
2. Jalankan server development Next.js:
   ```bash
   npm run dev
   ```
3. Buka browser di **[http://localhost:3000](http://localhost:3000)** untuk melihat dashboard web interaktif Anda! 🎉

---

### 🧪 Langkah Opsional: Menjalankan Script Pengujian Lokal
Jika Anda ingin mengetes alur agen LangGraph beserta evaluasinya langsung dari terminal tanpa membuka web browser:
1. Masuk ke folder `backend` dan aktifkan `venv`.
2. Jalankan script pengujian:
   ```bash
   python test_run.py
   ```
3. Alur agen (Generator, FAISS Retrieval, Evaluator Scopus, dan feedback loop) akan dicetak langsung ke konsol terminal Anda.

---

## 📡 API Reference

### `POST /api/generate-roadmap`

**Request Body:**

```json
{
  "user_query": "How can ensemble methods be optimised for imbalanced tabular datasets?",
  "research_focus": "Data Science — Ensemble Model Optimization"
}
```

**Response:**

```json
{
  "topic": "How can ensemble methods be optimised for imbalanced tabular datasets?",
  "focus": "Data Science — Ensemble Model Optimization",
  "current_draft": "## Literature Review\n\nRecent advances in ensemble...",
  "score": 8,
  "critique": "The draft demonstrates a strong critical synthesis...",
  "references": [
    "[1] Hyperparameter-Tuned Random Forest and XGBoost... — Chen, W. et al. (2024)",
    "[2] NLP-Driven Log Analysis for Network... — Yamamoto, H. et al. (2024)"
  ],
  "loop_count": 2
}
```

### `GET /health`

Returns `{"status": "ok", "timestamp": 1719072000.0}`

---

## 📊 LangSmith Dashboard

Every API call is automatically traced. To view traces:

1. Navigate to [smith.langchain.com](https://smith.langchain.com/)
2. Open the **`research-companion`** project
3. Click any run to inspect the full execution trace

**What you'll see:**
- 🔄 Each iteration of the refinement loop as nested spans
- 📝 Full LLM inputs/outputs for both Generator and Evaluator
- 🔍 Retrieved documents from the FAISS vector store
- ⏱ Latency and token usage per chain invocation
- 📈 Score progression across iterations

---

## 📄 License

This project is licensed under the MIT License.

---

<p align="center">
  Built with ❤️ using <strong>LangChain</strong> • <strong>LangGraph</strong> • <strong>LangSmith</strong> • <strong>FastAPI</strong> • <strong>Next.js</strong>
</p>
