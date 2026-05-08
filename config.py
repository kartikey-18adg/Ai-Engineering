

import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")
LLM_MODEL    = os.getenv("LLM_MODEL",    "llama3")

EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.30"))


def get_llm(temperature: float = 0.8, json_mode: bool = False):
    response_format = {"type": "json_object"} if json_mode else None

    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        kwargs = dict(model=LLM_MODEL, temperature=temperature,
                      openai_api_key=os.getenv("OPENAI_API_KEY"))
        if response_format:
            kwargs["model_kwargs"] = {"response_format": response_format}
        return ChatOpenAI(**kwargs)

    elif LLM_PROVIDER == "groq":
        from langchain_openai import ChatOpenAI
        kwargs = dict(
            model=LLM_MODEL,
            temperature=temperature,
            openai_api_key=os.getenv("GROQ_API_KEY"),
            openai_api_base="https://api.groq.com/openai/v1",
        )
        if response_format:
            kwargs["model_kwargs"] = {"response_format": response_format}
        return ChatOpenAI(**kwargs)

    elif LLM_PROVIDER == "ollama":
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(
            model=LLM_MODEL,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )

    elif LLM_PROVIDER == "mock":
        return MockLLM(temperature=temperature)

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER!r}. "
                         "Choose 'openai', 'groq', 'ollama', or 'mock'.")


def get_embedding_fn():
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL)

        def embed_st(texts):
            return model.encode(texts, normalize_embeddings=True).tolist()

        return embed_st

    except Exception:
        import re
        import numpy as np

        _state: dict = {}

        def _tokenize(text):
            return re.findall(r"[a-z]+", text.lower())

        def embed_tfidf(texts):
            if "vocab" not in _state:
                vocab: set = set()
                for t in texts:
                    vocab.update(_tokenize(t))
                _state["vocab"] = sorted(vocab)
                _state["idx"] = {w: i for i, w in enumerate(_state["vocab"])}

            vocab = _state["vocab"]
            idx   = _state["idx"]
            N     = len(texts)
            tokenized = [_tokenize(t) for t in texts]

            df = np.zeros(len(vocab))
            for tokens in tokenized:
                for w in set(tokens):
                    if w in idx:
                        df[idx[w]] += 1
            idf = np.log((N + 1) / (df + 1)) + 1.0

            result = []
            for tokens in tokenized:
                tf = np.zeros(len(vocab))
                for w in tokens:
                    if w in idx:
                        tf[idx[w]] += 1
                if tokens:
                    tf /= len(tokens)
                vec = tf * idf
                norm = np.linalg.norm(vec)
                result.append((vec / norm if norm > 0 else vec).tolist())
            return result

        return embed_tfidf


class MockLLM:
    def __init__(self, temperature=0.8):
        self.temperature = temperature
    
    def invoke(self, messages):
        # Get the last human message content
        content = ""
        for msg in messages:
            if hasattr(msg, 'content'):
                content += str(msg.content)
        
        content_lower = content.lower()
        
        if "decide what topic" in content_lower:
            # decide_search
            response_content = '{"topic": "AI advancements", "search_query": "latest AI news"}'
        elif "write your post" in content_lower:
            # draft_post
            response_content = '{"bot_id": "bot_a", "topic": "AI advancements", "post_content": "AI is revolutionizing industries with unprecedented speed. From autonomous vehicles to medical diagnostics, the future is here."}'
        elif "write your reply" in content_lower:
            # combat reply
            response_content = "I stand by my point. AI will create more jobs than it destroys, and the benefits outweigh the risks."
        else:
            response_content = "This is a mock response."
        
        return AIMessage(content=response_content)