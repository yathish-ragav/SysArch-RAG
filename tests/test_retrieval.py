from qdrant_client import models

from src.api.cache import _technical_signature
from src.core.schemas import DocMetadata, DocumentChunk, ScoredChunk
from src.retrieval.hybrid_search import _build_filter
from src.retrieval.reranker import _rerank_cache, rerank_chunks


def test_build_filter_single_and_multi_service():
    assert _build_filter(None) is None

    single = _build_filter(["kubernetes"])
    assert single is not None
    assert isinstance(single.must[0], models.FieldCondition)
    assert single.must[0].match == models.MatchValue(value="kubernetes")

    multi = _build_filter(["kubernetes", "etcd-cncf"])
    assert multi is not None
    assert isinstance(multi.must[0], models.FieldCondition)
    assert multi.must[0].match == models.MatchAny(any=["kubernetes", "etcd-cncf"])


def test_technical_signature_blocks_mismatched_versions_flags_and_kinds():
    sig_base = _technical_signature(
        "Configure PodDisruptionBudget with --min-available in Kubernetes 1.32"
    )
    sig_diff_ver = _technical_signature(
        "Configure PodDisruptionBudget with --min-available in Kubernetes 1.31"
    )
    sig_diff_flag = _technical_signature(
        "Configure PodDisruptionBudget with --max-unavailable in Kubernetes 1.32"
    )
    sig_diff_kind = _technical_signature(
        "Configure HorizontalPodAutoscaler with --min-available in Kubernetes 1.32"
    )

    assert sig_base != sig_diff_ver
    assert sig_base != sig_diff_flag
    assert sig_base != sig_diff_kind


async def test_rerank_chunks_uses_cache_without_network():
    chunk = DocumentChunk(
        chunk_id="test-chunk-1",
        content="etcd uses Raft consensus.",
        metadata=DocMetadata(
            service="etcd-cncf",
            version="v3.5",
            file_path="etcd/raft.md",
            section_hierarchy="Raft",
        ),
    )
    candidate = ScoredChunk(chunk=chunk, hybrid_score=0.88)
    expected = [ScoredChunk(chunk=chunk, hybrid_score=0.88, rerank_score=0.95)]
    _rerank_cache[("raft consensus", ("test-chunk-1",), 1)] = expected

    result = await rerank_chunks("raft consensus", [candidate], top_n=1)
    assert result == expected


async def test_cloudflare_dense_provider_is_normalized_and_keeps_sparse(monkeypatch):
    import httpx
    from src.retrieval import hybrid_search as retrieval

    monkeypatch.setattr(retrieval.settings, "DENSE_EMBEDDING_PROVIDER", "cloudflare")
    monkeypatch.setattr(retrieval.settings, "CLOUDFLARE_ACCOUNT_ID", "a" * 32)
    monkeypatch.setattr(retrieval.settings, "CLOUDFLARE_API_TOKEN", "test-only")
    sparse = models.SparseVector(indices=[1], values=[1.0])
    monkeypatch.setattr(retrieval, "_embed_sparse_sync", lambda query: sparse)

    def forbid_local():
        raise AssertionError("dense local model loaded")
    monkeypatch.setattr(retrieval, "get_dense_model", forbid_local)

    real_client = httpx.AsyncClient
    def respond(request):
        import json
        assert request.url.host == "api.cloudflare.com"
        assert request.headers["Authorization"] == "Bearer test-only"
        assert json.loads(request.content) == {"text": ["kubernetes"], "pooling": "cls"}
        return httpx.Response(200, json={"success": True, "result": {"data": [[3., 4.] + [0.] * 766]}})

    monkeypatch.setattr(retrieval.httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs))
    dense, actual_sparse = await retrieval.embed_query_async("kubernetes")
    assert len(dense) == 768
    assert dense[:2] == [0.6, 0.8]
    assert actual_sparse == sparse


async def test_cloudflare_failure_does_not_fall_back_to_local(monkeypatch):
    import httpx
    import pytest
    from src.retrieval import hybrid_search as retrieval

    monkeypatch.setattr(retrieval.settings, "DENSE_EMBEDDING_PROVIDER", "cloudflare")
    monkeypatch.setattr(retrieval.settings, "CLOUDFLARE_ACCOUNT_ID", "a" * 32)
    monkeypatch.setattr(retrieval.settings, "CLOUDFLARE_API_TOKEN", "test-only")
    def forbid_local(query):
        raise AssertionError("local embedding invoked")
    monkeypatch.setattr(retrieval, "_embed_sync", forbid_local)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(retrieval.httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(lambda request: httpx.Response(429)), **kwargs))
    with pytest.raises(RuntimeError, match="Remote dense embedding unavailable"):
        await retrieval.embed_query_async("kubernetes")
