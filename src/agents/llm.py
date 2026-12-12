"""The ONE place where the LLM (Groq) is called. Every call is logged:
  agent_call_log: agent, model, prompt, response, latency_ms, status
  failure_log   : every failed call (error text, prompt, latency)
Callers get the text back, or None, and must then use their own template fallback."""
import os
import time

from src import config

DEFAULT_MODEL = "openai/gpt-oss-20b"
RETRIES = 2


def call_llm(agent, prompt, log, max_tokens=2000):
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    if not config.GROQ_API_KEY:
        err = "GROQ_API_KEY is not set"
        log.add("agent_call_log", agent=agent, model=model, prompt=prompt, response="",
                latency_ms=0, status="no_api_key", attempt=0)
        log.add("failure_log", agent=agent, model=model, error=err, prompt=prompt[:2000], latency_ms=0)
        return None

    for attempt in range(1, RETRIES + 1):
        t0 = time.time()
        try:
            from groq import Groq
            client = Groq(api_key=config.GROQ_API_KEY, timeout=30)
            resp = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.3)
            text = (resp.choices[0].message.content or "").strip()
            latency = int((time.time() - t0) * 1000)
            if not text:   # reasoning models can spend the whole token budget on thinking
                raise ValueError("empty response (token budget used up before the answer)")
            log.add("agent_call_log", agent=agent, model=model, prompt=prompt, response=text,
                    latency_ms=latency, status="ok", attempt=attempt)
            return text
        except Exception as e:
            latency = int((time.time() - t0) * 1000)
            err = f"{type(e).__name__}: {e}"
            log.add("agent_call_log", agent=agent, model=model, prompt=prompt, response="",
                    latency_ms=latency, status="error", attempt=attempt)
            log.add("failure_log", agent=agent, model=model, error=err, prompt=prompt[:2000],
                    latency_ms=latency)
            if attempt < RETRIES:
                time.sleep(2 * attempt)
    return None