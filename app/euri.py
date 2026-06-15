from langchain_openai import ChatOpenAI

from app.settings import (
    EURI_API_KEY,
    MODEL_NAME
)

def get_llm():

    return ChatOpenAI(
        api_key=EURI_API_KEY,
        base_url="https://api.euron.one/api/v1/euri",
        model=MODEL_NAME,
        temperature=0,
        max_tokens=1000
    )