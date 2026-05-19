import os
import requests

BASE_URL = os.environ.get("QWEN_BASE_URL", "http://ailab3.samk.fi:2084/v1")
API_KEY = os.environ.get("AILAB_API_KEY")

headers = {
    "Authorization": f"Bearer {API_KEY}",
}

response = requests.get(f"{BASE_URL}/models", headers=headers)

print("Status:", response.status_code)
print(response.text)

