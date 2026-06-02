import os
import pickle
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

CACHE_FILE = "events_data.pkl"
BATCH_SIZE = 50

if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "rb") as f:
        existing = pickle.load(f)
    events = existing["events"]
    embeddings = existing["embeddings"]
    next_idx = len(events)
else:
    events = []
    embeddings = []
    next_idx = 0

dataset = load_dataset("kasnerz/eventnarrative", split="train")
total = len(dataset)

new_count = min(BATCH_SIZE, total - next_idx)

if new_count <= 0:
    print(f"Already at {len(events)} events. Nothing to add.")
    exit(0)

new_events = []
names = []

for i in range(next_idx, next_idx + new_count):
    name = dataset[i]["Event_Name"]
    new_events.append({
        "id": i,
        "name": name,
        "text": dataset[i]["narration"]
    })
    names.append(name)

model = SentenceTransformer('all-MiniLM-L6-v2')
new_embeddings = model.encode(names)

if len(embeddings) > 0:
    embeddings = np.vstack([embeddings, new_embeddings])
else:
    embeddings = new_embeddings

events.extend(new_events)

with open(CACHE_FILE, "wb") as f:
    pickle.dump({
        "events": events,
        "embeddings": embeddings,
        "model_name": "all-MiniLM-L6-v2"
    }, f)

print(f"Added {new_count} events. Total: {len(events)}")