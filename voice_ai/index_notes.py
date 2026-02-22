import os
import json
import chromadb
from sentence_transformers import SentenceTransformer

NOTES_FOLDER = "Notes"
VECTOR_DB_PATH = "vector_db"

os.makedirs(VECTOR_DB_PATH, exist_ok=True)

print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Connecting to Vector DB...")
client = chromadb.PersistentClient(path=VECTOR_DB_PATH)

collection = client.get_or_create_collection(name="knowledge")


def index_notes():

    print("📚 Indexing Notes...")

    total = 0

    for file in os.listdir(NOTES_FOLDER):

        if file.endswith(".json"):

            path = os.path.join(NOTES_FOLDER, file)

            print("Processing:", file)

            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for i, item in enumerate(data):

                text = item.get("content", "")

                if not text:
                    continue

                embedding = embed_model.encode(text).tolist()

                collection.add(
                    documents=[text],
                    embeddings=[embedding],
                    ids=[file + "_" + str(i)]
                )

                total += 1

    print("✅ Notes Indexed Successfully")
    print("Total stored:", collection.count())


if __name__ == "__main__":
    index_notes()
