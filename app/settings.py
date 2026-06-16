from dotenv import load_dotenv
import os


load_dotenv()

EURI_API_KEY = os.getenv("EURI_API_KEY")

MODEL_NAME = os.getenv(
    "EURI_MODEL",
    "gemini-3-flash"
)


CHROMA_PATH = "./chroma_db"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

PDF_FOLDER = "./data/papers"