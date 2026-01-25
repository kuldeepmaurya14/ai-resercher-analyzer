import os
from pinecone import Pinecone
import time
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
index_name = "research-papers"

# Delete old 1536-dim index
try:
    indexes = pc.list_indexes().names()
    print("Current indexes:", indexes)
    if index_name in indexes:
        print("🗑️ Deleting old 1536-dim index...")
        pc.delete_index(index_name)
        time.sleep(40)
        print("✅ Deleted")
except Exception as e:
    print(f"Delete error: {e}")

# Create NEW 768-dim index for Jina
print("🎯 Creating NEW 768-dim index...")
try:
    pc.create_index(
        name=index_name,
        dimension=768,  # ← JINA EMBEDDINGS = 768
        metric="cosine",
        spec={"serverless": {"cloud": "aws", "region": "us-east-1"}}
    )
    print("⏳ Waiting 90 seconds for index to be ready...")
    time.sleep(90)
    
    index = pc.Index(index_name)
    stats = index.describe_index_stats()
    print("✅ NEW INDEX READY!")
    print(f"   Dimension: 768")
    print(f"   Vectors: {stats['total_vector_count']}")
except Exception as e:
    print(f"Create error: {e}")
