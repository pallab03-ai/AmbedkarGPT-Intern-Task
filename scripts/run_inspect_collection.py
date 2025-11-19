import sys
import os
# Ensure project root is on sys.path so local modules can be imported
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import chromadb
from chromadb.config import Settings
from retriever import inspect_vector_store

print('Opening chroma client...')
client = chromadb.PersistentClient(path='./chroma_db', settings=Settings(allow_reset=True))
print('Listing collections:', [c.name for c in client.list_collections()])
try:
    collection = client.get_collection('ambedkar_speech')
    print('Got collection:', type(collection), repr(collection))
except Exception as e:
    print('Error getting collection:', e)
    raise

print('\nCalling inspect_vector_store(collection)')
report = inspect_vector_store(collection)
print('\nInspect report:')
print(report)
