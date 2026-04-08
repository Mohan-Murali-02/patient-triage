import httpx
try:
    r = httpx.post("http://localhost:8000/reset", json={"task": "easy"})
    print(f"Status: {r.status_code}")
    print(f"Response: {r.text}")
except Exception as e:
    print(f"Error: {e}")
