from app.docs import retriever
from tests.rag_cases import CASES, recall_at_k

score, per = recall_at_k(retriever, CASES)
print(f"recall@2 = {score:.2f}")
for q, r in per:
    if r < 1:
        print(f"  MISS ({r:.2f}): {q}")


