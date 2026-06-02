# Historical Event Storyteller

A multi-agent Retrieval-Augmented Generation (RAG) system that retrieves historical events using semantic search and rewrites them as short, age-appropriate children's stories using a Groq-hosted LLM. The workflow is orchestrated with LangGraph, while sentence-transformers provide vector embeddings for retrieval.

---

## Overview

The system uses two specialized agents coordinated by a supervisor:

* **Searcher Agent** – Uses vector similarity search to find the most relevant historical event from an indexed dataset.
* **Writer Agent** – Takes the retrieved event and generates a simplified children's story using vocabulary suitable for ages 5–8.
* **Supervisor** – Manages workflow state, coordinates agent execution, and determines when the task is complete.

The story generation step relies on prompt engineering with task-specific constraints, including output length limits, age-appropriate vocabulary, content filtering, and positive story endings.

### Workflow

```text
User Query
     │
     ▼
Searcher Agent
(Vector Retrieval)
     │
     ▼
Retrieved Event
     │
     ▼
Writer Agent
(Children's Story Generation)
     │
     ▼
Generated Story
     │
     ▼
Evaluation Log
```

---

## Features

* Multi-agent architecture using LangGraph
* Semantic search over historical events
* Pre-computed vector embeddings for fast retrieval
* Children's story generation using a Groq LLM
* Query and response logging for evaluation
* Docker support

---

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd historical_to_children
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy the example environment file:

```bash
cp .env.example .env
```

Then open `.env` and add your Groq API key after:

```env
GROQ_API_KEY=
```

For example:

```env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
```

### 5. Run the Application

```bash
python main.py
```

---

## Docker Deployment

Build the image:

```bash
docker build -t historical-rag .
```

Run the container:

```bash
docker run -it --rm --env-file .env historical-rag
```

The Docker setup is included mainly for convenience and reproducibility. During development, running the application directly from a virtual environment is usually faster since you do not need to rebuild the image after code changes.

---

## Dataset

The system uses the **kasnerz/eventnarrative** dataset from Hugging Face, which contains Wikipedia-derived historical event descriptions.

The dataset was chosen because event titles are clean, semantically meaningful, and cover a broad range of historical topics, making them suitable for retrieval.

---

## Extending the Event Index

The repository includes a utility script for expanding the retrieval index.

Run:

```bash
python extend_events_data.py
```

Each execution adds 50 additional historical events to `events_data.pkl` and generates embeddings for the new entries. Existing embeddings are preserved, so the index can be expanded incrementally without rebuilding it from scratch.

You can run the script multiple times to gradually increase the size and coverage of the historical event collection available for retrieval.

---

## Usage

After starting the application, enter a historical query:

```text
🔎 Your query: what is deep blue? tell me a story about it!
```

The system will:

1. Convert the query into an embedding.
2. Search for the closest historical event using cosine similarity.
3. Retrieve the best matching event.
4. Generate a children's story from the event.
5. Log the interaction to `evaluation_log.jsonl`.

To exit:

```text
quit
```

### Example

#### Input

```text
what is deep blue? tell me a story about it!
```

#### Retrieved Event

```text
Deep Blue versus Kasparov, 1996, Game 1
```

#### Generated Story

```text
Once upon a time, a super-smart computer named Deep Blue played chess against
a world champion named Garry Kasparov. In their first game, Deep Blue made a
clever move that surprised everyone. Kasparov was impressed and later won the
match. People learned that computers could be very good at thinking, but
humans were still champions too.
```

---

## Dependencies

### Core Framework

* `langgraph` – Multi-agent orchestration framework
* `langchain-core` – Tools and utility abstractions

### Retrieval

* `sentence-transformers` – Embedding generation
* `numpy` – Similarity calculations

### LLM Integration

* `openai` – OpenAI-compatible client used for Groq API access

### Data Loading

* `datasets` – Hugging Face dataset loading and processing

---

## Technical Notes

### Retrieval and Embeddings

The retrieval index is stored in `events_data.pkl` and contains embeddings for more than 500 historical events generated using the `all-MiniLM-L6-v2` sentence transformer model.

Pre-computing embeddings keeps startup time low and avoids recomputing vectors each time the application runs.

* Model: `all-MiniLM-L6-v2`
* Vector dimensions: `384`
* Similarity metric: Cosine similarity
* Retrieval is performed on event titles rather than event descriptions

### Generation

* Groq-hosted Llama models typically generate responses within 1–2 seconds
* Stories are constrained to short, child-friendly narratives
* Vocabulary is tailored for approximately ages 5–8

### Observability

Every interaction is recorded in `evaluation_log.jsonl`, including:

* Timestamp
* User query
* Retrieved event
* Generated story

This provides a simple way to inspect retrieval results and generated outputs during testing.
