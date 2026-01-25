import os
from dotenv import load_dotenv
import pinecone
from groq import Groq

load_dotenv()

print("🔍 Testing Environment...")
print(f"PINECONE_API_KEY: {'✅ Set' if os.getenv('PINECONE_API_KEY') else '❌ Missing'}")
print(f"GROQ_API_KEY: {'✅ Set' if os.getenv('GROQ_API_KEY') else '❌ Missing'}")
print(f"EMBEDDING_API_KEY: {'✅ Set' if os.getenv('EMBEDDING_API_KEY') else '❌ Missing'}")

try:
    pc = pinecone.Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
    print("✅ Pinecone connection successful")
except Exception as e:
    print(f"❌ Pinecone error: {e}")

try:
    client = Groq(api_key=os.getenv('GROQ_API_KEY'))
    chat_completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": "Say 'Hello World'"}],
        max_tokens=10
    )
    print("✅ Groq API working:", chat_completion.choices[0].message.content)
except Exception as e:
    print(f"❌ Groq error: {e}")

print("\n🎉 Setup test complete!")
