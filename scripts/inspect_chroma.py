import chromadb
from chromadb.config import Settings

print('Creating Chromadb PersistentClient...')
client = chromadb.PersistentClient(path='./chroma_db', settings=Settings(allow_reset=True))
settings_obj = getattr(client, '_settings', None)
print('Type of client._settings:', type(settings_obj))
print('repr(settings_obj):', repr(settings_obj))
try:
    print('persist_directory attribute on settings_obj:', getattr(settings_obj, 'persist_directory', None))
except Exception as e:
    print('Error getting persist_directory attr:', e)
print('\nSample of client object attrs:')
print([a for a in dir(client) if not a.startswith('__')][:40])
