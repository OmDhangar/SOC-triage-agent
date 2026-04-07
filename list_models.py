import os
import httpx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("HF_TOKEN")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")

print(f"Checking available models at: {API_BASE_URL}")

try:
    resp = httpx.get(
        f"{API_BASE_URL}/models",
        headers={"Authorization": f"Bearer {API_KEY}"},
        timeout=10.0
    )
    if resp.status_code == 200:
        models = resp.json().get("data", [])
        print(f"Found {len(models)} models.")
        for m in models[:10]:
            print(f" - {m['id']}")
    else:
        print(f"Failed to list models. Status: {resp.status_code} | Body: {resp.text}")
except Exception as e:
    print(f"Error: {e}")
