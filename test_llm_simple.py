import os
import requests

BASE_URL = os.environ.get("QWEN_BASE_URL", "http://ailab3.samk.fi:2084/v1")
API_URL = f"{BASE_URL}/chat/completions"

MODEL = "Qwen3.5-397B-A17B-NVFP4"
API_KEY = os.environ.get("AILAB_API_KEY")

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

payload = {
    "model": "Qwen3.5-397B-A17B-NVFP4",
    "messages": [
        {
            "role": "user",
            "content": "Say hello."
        }
    ],
    "temperature": 0.0,
    "max_tokens": 20,
}

response = requests.post(API_URL, headers=headers, json=payload)

print("URL:", API_URL)
print("Status Code:", response.status_code)
print(response.text)

