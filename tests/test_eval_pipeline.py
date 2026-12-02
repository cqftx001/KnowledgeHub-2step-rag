from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from evaluation.judge import AnswerJudge, parse_json, strip_thinking
from evaluation.retrievers import (
    BM25Retriever,
    reciprocal_rank_fusion,
    tokenize,
)
from evaluation.run_eval import main


def doc(source: str, index: int, text: str) -> Document:
    return Document(
        page_content=text, metadata={"source": source, "chunk_index": index}
    )


def test_tokenize_mixes_latin_words_and_cjk_bigrams() -> None:
    assert tokenize("Redis 缓存穿透") == ["redis", "缓存", "存穿", "穿透"]


def test_bm25_ranks_keyword_match_first() -> None:
    chunks = [
        doc("a.md", 0, "TCP three-way handshake"),
        doc("b.md", 0, "Redis persistence with AOF"),
    ]
    assert BM25Retriever(chunks).retrieve("AOF persistence", 2)[0] is chunks[1]


def test_rrf_rewards_agreement_between_lists() -> None:
    a, b, c = doc("x", 0, "a"), doc("x", 1, "b"), doc("x", 2, "c")
    fused = reciprocal_rank_fusion([[a, b, c], [b, c, a]])
    assert fused[0].metadata["chunk_index"] == 1


def test_judge_parses_json_and_thinking() -> None:
    assert strip_thinking("<think>hmm</think> ok") == "ok"
    assert parse_json('noise {"refused": true} noise') == {"refused": True}

    model = FakeListChatModel(
        responses=[
            '{"claims": [{"claim": "x", "supported": true},'
            ' {"claim": "y", "supported": false}]}',
            '{"score": 2, "reason": "ok"}',
            '{"refused": false}',
        ]
    )
    verdict = AnswerJudge(model).judge(
        question="q", context="c", answer="a", reference="r", answerable=True
    )
    assert verdict.faithfulness == 0.5
    assert verdict.correctness == 1.0
    assert verdict.refused is False
    assert verdict.parse_failures == 0


def test_offline_run_produces_report(tmp_path) -> None:
    report = main(["--embeddings", "hashing", "--output-dir", str(tmp_path)])

    assert set(report["retrieval"]) == {"dense", "bm25", "hybrid"}
    assert report["unreachable_evidence"] == []
    for result in report["retrieval"].values():
        assert 0.0 <= result["summary"]["hit@5"] <= 1.0
        assert len(result["questions"]) == report["config"]["questions_answerable"]

    [run_dir] = tmp_path.iterdir()
    assert (run_dir / "report.json").is_file()
    assert (run_dir / "report.md").is_file()


def test_generation_path_runs_with_fake_models(tmp_path, monkeypatch) -> None:
    import langchain_ollama

    import app.providers.ollama.chat_model as chat_model_module

    monkeypatch.setattr(
        chat_model_module,
        "create_chat_model",
        lambda settings: FakeListChatModel(responses=["<think>x</think>Answer."]),
    )

    class FakeJudge(FakeListChatModel):
        def __init__(self, **kwargs) -> None:
            super().__init__(
                responses=[
                    '{"claims": [{"claim": "Answer", "supported": true}]}',
                    '{"score": 1, "reason": "partial"}',
                    '{"refused": false}',
                ]
            )

    monkeypatch.setattr(langchain_ollama, "ChatOllama", FakeJudge)

    report = main(
        [
            "--embeddings",
            "hashing",
            "--retrievers",
            "bm25",
            "--generate",
            "--limit",
            "3",
            "--output-dir",
            str(tmp_path),
        ]
    )

    generation = report["generation"]
    assert generation["retriever"] == "bm25"
    assert [q["answer"] for q in generation["questions"]] == ["Answer."] * 3
    assert generation["summary"]["faithfulness"] == 1.0
