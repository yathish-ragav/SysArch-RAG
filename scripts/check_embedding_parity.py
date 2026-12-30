"""Compare Cloudflare CLS vectors against the existing local index model.

Run locally with CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN from your
environment. No corpus or credentials are written, and no Qdrant changes occur.
"""
import asyncio
import math

from src.core.config import settings
from src.retrieval.hybrid_search import _embed_cloudflare, get_dense_model

QUERIES = [
    "What is the difference between readiness and liveness probes?",
    "How does Kubernetes configure a PodDisruptionBudget?",
    "How do EKS managed node groups compare with Fargate?",
    "How does etcd determine a Raft leader?",
    "How does the Kubernetes scheduler select a node?",
    "What is the role of Amazon VPC CNI in EKS?",
]

async def main():
    if settings.DENSE_EMBEDDING_PROVIDER != "cloudflare":
        raise SystemExit("Set DENSE_EMBEDDING_PROVIDER=cloudflare")
    local = list(get_dense_model().embed(QUERIES))
    scores = []
    for query, original in zip(QUERIES, local, strict=True):
        remote = await _embed_cloudflare(query)
        cosine = math.fsum(float(a) * b for a, b in zip(original, remote, strict=True))
        scores.append(cosine)
        print(f"{cosine:.6f}  {query}")
    print(f"Minimum cosine: {min(scores):.6f}")
    # A sanity gate, not a substitute for a held-out retrieval/answer comparison.
    if min(scores) < 0.97:
        raise SystemExit("Parity sanity gate failed; do not enable remote provider on the current index.")

if __name__ == "__main__":
    asyncio.run(main())
