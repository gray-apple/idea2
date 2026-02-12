import requests
import time
import sys

BASE_URL = "http://0.0.0.0:10006"

# 1. Health check
print("=== Health Check ===")
try:
    resp = requests.get(f"{BASE_URL}/health", timeout=5)
    print(f"Status: {resp.status_code}, Body: {resp.json()}")
except requests.exceptions.ConnectionError:
    print("ERROR: Cannot connect to server. Is it running on port 10006?")
    sys.exit(1)

# 2. Generate endpoint
print("\n=== Generate ===")
# image_path = "da8a6a34c069fd21598b507e4e7f43d9dd1fffae91112ac4b31ae3bfd8cc8382.png" bth
# image_path = "be0e1d50-3848-479a-a597-79764a4a1ca9.png" bth
# image_path = "ba2a164ec42de9fa86b722db2985df153b8e402573bbe4e9bfe70ebef375cd72.png" bth
image_path = "87e58356a3ba1f400d50fb3efc7e805e0366a0717f1dcc3b2b758a149016db35.png" 
# image_path = "77a808cea139defc3f13d4d2526807cca1257ed4c13fe95d0c46419502d3b8a4.png"
# image_path = "30a5d3d5db4cbbb6951a01984224bc547ba3f40e58ccb083435ec3d464030b9a.png"
# image_path = "6fda8de8892efa01071582592b9ef5bd512ab18af9e56822b3be30ba5254e599.png"
# image_path = "0f299ceac7a640c08f9d4d6a5db810ea752ffb969de87b74d0dc3e26f9bb190e.png"  #fail

with open(image_path, "rb") as img:
    files = {"prompt_image_file": img}
    data = {"seed": 524294358}

    start = time.time()
    response = requests.post(f"{BASE_URL}/generate", files=files, data=data)
    elapsed = time.time() - start

print(f"Status: {response.status_code}")
print(f"Time: {elapsed:.2f}s")
print(f"Content-Type: {response.headers.get('content-type')}")
print(f"Response size: {len(response.content)} bytes ({len(response.content) / 1024 / 1024:.2f} MB)")

if response.status_code == 200:
    output_path = "sample_model.glb"
    with open(output_path, "wb") as f:
        f.write(response.content)
    print(f"Saved to {output_path}")
else:
    print(f"Error: {response.text[:500]}")
