import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://host.docker.internal:11434')
LLM_MODEL = os.getenv('LLM_MODEL', 'codellama:7b')
CHROMA_DB_PATH = os.getenv('CHROMA_DB_PATH', 'chroma_db')
DEFAULT_COLLECTION = os.getenv('DEFAULT_COLLECTION', 'code_mentor_collection')
