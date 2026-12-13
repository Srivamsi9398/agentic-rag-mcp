from agentic_rag.retrieval import Retriever, chunk, tokenize


def test_chunk_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(300))
    parts = chunk(text, size=120, overlap=30)
    assert parts[0][0] == 0 and parts[1][0] == 90
    assert parts[-1][1].split()[-1] == "w299"


def test_short_text_single_chunk():
    assert chunk("a b c") == [(0, "a b c")]


def test_rrf_rewards_agreement():
    fused = Retriever.rrf([1, 2, 3], [3, 1, 4], k=3)
    assert fused[0] in (1, 3) and set(fused) <= {1, 2, 3, 4}


def test_tokenize():
    assert tokenize("Super Bowl 50!") == ["super", "bowl", "50"]
