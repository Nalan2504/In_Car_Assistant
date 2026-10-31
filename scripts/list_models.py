import os

from dotenv import load_dotenv

load_dotenv()


def list_gemini():
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    names = []
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if "generateContent" in actions:
            names.append(model.name.removeprefix("models/"))
    print(f"GEMINI ok: {len(names)} models support generateContent")
    for name in sorted(names):
        print("  ", name)


def list_nvidia():
    from openai import OpenAI

    client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"])
    ids = sorted(model.id for model in client.models.list())
    print(f"NVIDIA ok: {len(ids)} models")
    wanted = ("llama", "mistral", "qwen", "gpt-oss", "nemotron", "deepseek", "gemma")
    for model_id in ids:
        if any(word in model_id.lower() for word in wanted):
            print("  ", model_id)


for fn in (list_gemini, list_nvidia):
    try:
        fn()
    except Exception as error:
        print(f"{fn.__name__} FAILED: {type(error).__name__}: {str(error)[:300]}")
