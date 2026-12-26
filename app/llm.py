"""Chat model factory: switch providers with an environment variable, not a code change.
Provider packages other than Groq are optional installs (see requirements-optional.txt)."""
from langchain_core.language_models import BaseChatModel

from . import config


def make_chat_model(provider: str, model: str) -> BaseChatModel:
    t = config.LLM_TEMPERATURE
    if provider == "groq":
        from langchain_groq import ChatGroq
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (free key at console.groq.com).")
        return ChatGroq(model=model, temperature=t, max_retries=2, api_key=config.GROQ_API_KEY)
    if provider == "openai":
        from langchain_openai import ChatOpenAI  # pip install langchain-openai; OPENAI_API_KEY
        return ChatOpenAI(model=model, temperature=t, max_retries=2)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # pip install langchain-anthropic; ANTHROPIC_API_KEY
        return ChatAnthropic(model=model, temperature=t, max_retries=2)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI  # pip install langchain-google-genai; GOOGLE_API_KEY
        return ChatGoogleGenerativeAI(model=model, temperature=t, max_retries=2)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use groq, openai, anthropic or google.")


def make_agent_llm(tools):
    """Primary model with tools bound, falling back to a second model on errors such as rate limits."""
    primary = make_chat_model(config.LLM_PROVIDER, config.LLM_MODEL).bind_tools(tools)
    if not config.LLM_FALLBACK_MODEL:
        return primary
    fallback = make_chat_model(config.LLM_PROVIDER, config.LLM_FALLBACK_MODEL).bind_tools(tools)
    return primary.with_fallbacks([fallback])
