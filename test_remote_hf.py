import httpx
import json

base_url = "https://mohan-murali-11-patient-triage.hf.space"

def test_endpoint(endpoint, method="GET", data=None):
    url = f"{base_url}{endpoint}"
    print(f"Testing {method} {url}...")
    try:
        if method == "POST":
            r = httpx.post(url, json=data, timeout=30.0)
        else:
            r = httpx.get(url, timeout=30.0)
        
        print(f"Status Code: {r.status_code}")
        try:
            print(f"Response: {json.dumps(r.json(), indent=2)}")
        except:
            print(f"Response (text): {r.text[:200]}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    print("--- Health Check ---")
    test_endpoint("/health")
    
    print("\n--- Reset Check (with body) ---")
    test_endpoint("/reset", method="POST", data={"task": "easy"})
    
    print("\n--- Reset Check (no body) ---")
    test_endpoint("/reset", method="POST", data=None)
