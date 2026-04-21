"""
test_local.py — Run this AFTER ingest.py to verify your server works locally.
Start the server first: uvicorn main:app --port 8080
Then run: python test_local.py
"""

import httpx

BASE = "http://localhost:8080"

TEST_QUESTIONS = [
    # Revenue & Margins
    "What was Apple's total revenue in FY2022?",
    "What was Microsoft's operating margin in FY2023?",
    "What was Netflix's net income in FY2022?",

    # Year-over-Year
    "How did Amazon's revenue change from FY2021 to FY2022?",

    # Risk Factors
    "What are the main risk factors disclosed by Apple in their 2022 10-K?",

    # Segment Performance
    "What were Apple's revenue breakdowns by product segment in FY2022?",
    "What was Amazon's AWS revenue as a percentage of total revenue?",

    # Cross-Company
    "Which company had the highest operating margin among the four companies?",
    "Which of the four companies had the highest total revenue?",
]

def test():
    # Health check
    r = httpx.get(f"{BASE}/health")
    print(f"Health: {r.status_code} — {r.json()}\n")
    assert r.status_code == 200

    for q in TEST_QUESTIONS:
        print(f"Q: {q}")
        r = httpx.post(f"{BASE}/query", json={"question": q}, timeout=30)
        data = r.json()
        print(f"A: {data['answer'][:200]}...")
        print(f"   Citations: {len(data.get('citations', []))} | Latency: {data.get('latency_ms')}ms | Confidence: {data.get('confidence')}")
        # Validate required fields
        assert data.get("answer"), "Missing answer"
        assert len(data.get("citations", [])) >= 1, "Missing citations!"
        for c in data["citations"]:
            assert c.get("company"), f"Citation missing company: {c}"
            assert c.get("document"), f"Citation missing document: {c}"
            assert c.get("section"), f"Citation missing section: {c}"
            assert c.get("excerpt"), f"Citation missing excerpt: {c}"
        print("   ✓ All citation fields present\n")

    print("All tests passed!")

if __name__ == "__main__":
    test()
