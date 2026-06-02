import pickle
import os
from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import numpy as np
from datetime import datetime
import json
from typing import TypedDict, List, Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool

load_dotenv()
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


print("\n📂 Loading events and embeddings...")
with open("events_data.pkl", "rb") as f:
    data = pickle.load(f)

events = data["events"]
embeddings = data["embeddings"]
print(f"   ✅ Loaded {len(events)} events")

model = SentenceTransformer('all-MiniLM-L6-v2')

@tool
def search_historical_events(query: str) -> str:
    """Search for historical events by semantic meaning. Returns the best matching event name and description."""
    print(f"      🔧 [Tool] search_historical_events called with: '{query}'")
    query_embedding = model.encode([query])[0]
    best_idx = None
    best_score = -1
    for i, emb in enumerate(embeddings):
        sim = np.dot(query_embedding, emb) / (np.linalg.norm(query_embedding) * np.linalg.norm(emb))
        if sim > best_score:
            best_score = sim
            best_idx = i
    event = events[best_idx]
    result = f"Event: {event['name']}\nDescription: {event['text']}\nRelevance: {best_score:.3f}"
    print(f"      ✅ [Tool] Found: {event['name']} (score: {best_score:.3f})")
    return result

@tool
def write_children_story(event_name: str, historical_text: str) -> str:
    """Rewrite a historical event as a short children's story (3-6 sentences, simple words, positive ending)."""
    print(f"      🔧 [Tool] write_children_story called for: {event_name}")
    prompt = f"""
Rewrite this historical event as a short children's story (3-6 sentences).

Rules:
- Simple words for age 5-8
- Remove scary details
- Add positive ending

Event: {event_name}
Text: {historical_text}

Children's story:
"""
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You write short, simple children's stories."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=300
        )
        story = response.choices[0].message.content.strip()
        print(f"      ✅ [Tool] Story generated ({len(story)} characters)")
        return story
    except Exception as e:
        print(f"      ❌ [Tool] Error: {e}")
        return f"Once upon a time, {event_name} happened."

class AgentState(TypedDict):
    query: str
    search_result: str
    event_name: str
    event_text: str
    story: str
    messages: List[dict]

def searcher_agent(state: AgentState) -> AgentState:
    print(f"\n   🔍 [Searcher Agent] STARTING")
    print(f"      Query: '{state['query']}'")
    result = search_historical_events.invoke({"query": state["query"]})
    lines = result.split("\n")
    state["search_result"] = result
    state["event_name"] = lines[0].replace("Event: ", "")
    state["event_text"] = lines[1].replace("Description: ", "")
    print(f"   ✅ [Searcher Agent] COMPLETE → found '{state['event_name']}'")
    return state

def writer_agent(state: AgentState) -> AgentState:
    print(f"\n   ✍️ [Writer Agent] STARTING")
    print(f"      Event: '{state['event_name']}'")
    story = write_children_story.invoke({
        "event_name": state["event_name"],
        "historical_text": state["event_text"]
    })
    state["story"] = story
    print(f"   ✅ [Writer Agent] COMPLETE → story length: {len(story)} chars")
    return state

def supervisor(state: AgentState) -> Literal["searcher", "writer", END]:
    if state.get("story"):
        print(f"\n   🎯 [Supervisor] Story exists → END")
        return END
    if state.get("event_name"):
        print(f"\n   🎯 [Supervisor] Event found, no story yet → WRITER")
        return "writer"
    print(f"\n   🎯 [Supervisor] No event yet → SEARCHER")
    return "searcher"

print("\n🏗️ Building multi-agent workflow...")
workflow = StateGraph(AgentState)
workflow.add_node("searcher", searcher_agent)
workflow.add_node("writer", writer_agent)
workflow.set_entry_point("searcher")
workflow.add_conditional_edges("searcher", supervisor)
workflow.add_conditional_edges("writer", supervisor)
app = workflow.compile()
print("   ✅ Multi-agent workflow ready")

def log_evaluation(query, event_name, story):
    with open("evaluation_log_langgraph.jsonl", "a") as f:
        f.write(json.dumps({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "matched_event": event_name,
            "story": story
        }) + "\n")

print("\n" + "=" * 60)
print("📖 MULTI-AGENT RAG SYSTEM (LangGraph)")
print("=" * 60)
print("\n🤖 Agents: Searcher → Writer → Supervisor")
print("Enter 'quit' to exit\n")

while True:
    query = input("🔎 Your query: ").strip()
    if query.lower() == 'quit':
        break
    if not query:
        continue
    
    print("\n" + "🚀" * 15 + " WORKFLOW START " + "🚀" * 15)
    
    try:
        final_state = app.invoke({"query": query, "search_result": "", "event_name": "", "event_text": "", "story": "", "messages": []})
        
        print("\n" + "=" * 60)
        print("📖 RESULT")
        print("=" * 60)
        print(f"\n📜 Event: {final_state['event_name']}")
        print(f"\n📖 Story:\n{final_state['story']}")
        print("\n" + "=" * 60)
        
        log_evaluation(query, final_state['event_name'], final_state['story'])
        print("\n📝 Logged to evaluation_log_langgraph.jsonl")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
    
    print("\n" + "-" * 60)

print("\n✅ Goodbye!")