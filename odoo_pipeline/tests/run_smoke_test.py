"""Smoke test: verify all modules import and basic functionality works."""
import sys
import traceback

tests_passed = 0
tests_failed = 0

def _run_test(name, fn):
    global tests_passed, tests_failed
    try:
        fn()
        print(f"  PASS: {name}")
        tests_passed += 1
    except Exception as e:
        print(f"  FAIL: {name} - {e}")
        traceback.print_exc()
        tests_failed += 1

# ── Schema tests ──
def t_schema():
    from odoo_pipeline.schemas.entry_schema import PipelineEntry, CommitType
    entry = PipelineEntry(
        instruction="Fix the sale order total calculation in Odoo 18",
        output="def compute_total(self): return sum(self.line_ids.mapped('price'))",
        metadata={"commit": "abc1234", "version": "18.0", "date": "2024-01", "file": "sale.py"}
    )
    assert entry.id is not None
    assert entry.metadata.commit == "abc1234"

# ── Ops tests ──
def t_filters():
    from odoo_pipeline.ops.filters import apply_filters
    entry = {"output": "def hello(): return 42", "instruction": "Fix the method",
             "metadata": {"file": "test.py"}, "input": ""}
    passed, reason = apply_filters(entry)
    assert passed, f"Should pass: {reason}"

def t_scorers():
    from odoo_pipeline.ops.scorers import calculate_quality_score
    entry = {"instruction": "Fix the total calculation in sale module",
             "output": "def compute(): pass", "metadata": {
                 "lines_added": 10, "lines_deleted": 5, "complexity_score": 5,
                 "type": "FIX", "issue_refs": [], "semantic_changes": ["compute_added"]}}
    score = calculate_quality_score(entry)
    assert score > 0, f"Score should be positive: {score}"

def t_formatters():
    from odoo_pipeline.ops.formatters import FORMAT_REGISTRY, format_openai_chat
    assert len(FORMAT_REGISTRY) >= 4
    entry = {"instruction": "Fix it", "input": "code", "output": "fixed code"}
    result = format_openai_chat(entry)
    assert "messages" in result
    assert len(result["messages"]) == 3

# ── Resource tests ──
def t_presidio():
    from odoo_pipeline.resources.presidio_engine import PresidioEngine
    engine = PresidioEngine(code_aware=True)
    result = engine.scrub_entry({
        "instruction": "Fix it", "input": "", "output": "code",
        "metadata": {"author": "Alice"}})
    assert result["metadata"]["author"] == "A."

def t_benchmark():
    from odoo_pipeline.resources.benchmark_store import BenchmarkStore
    store = BenchmarkStore(ngram_order=3)
    result = store.check_contamination("def hello world function test")
    assert result["is_clean"] is True

def t_embedding():
    from odoo_pipeline.resources.embedding_service import EmbeddingService
    svc = EmbeddingService(model_name="nonexistent", device="cpu")
    # Should fall back gracefully
    emb = svc.embed_single("def hello(): return 42")
    assert emb is not None
    assert len(emb) > 0

def t_mlflow():
    from odoo_pipeline.resources.mlflow_tracker import MLflowTracker
    tracker = MLflowTracker(tracking_uri="mlruns", experiment_name="test")
    # Should not crash even without mlflow
    tracker.log_metric("test", 1.0)

# ── Asset tests ──
def t_quality():
    from odoo_pipeline.assets.quality import QualityValidator
    v = QualityValidator({"quality": {}})
    valid, reason = v.validate_entry({
        "instruction": "Fix the sale order total computation method",
        "output": "def compute_total(self): return sum(prices)" * 3,
        "input": ""})
    assert valid, f"Should be valid: {reason}"

def t_dedup():
    from odoo_pipeline.assets.deduplication import MinHashDeduplicator
    d = MinHashDeduplicator(num_perms=64, threshold=0.7)
    text = "def compute_total(self): return sum(line.price for line in self.order_lines)"
    assert d.is_near_duplicate(text) is False
    assert d.is_near_duplicate(text) is True

def t_curation():
    from odoo_pipeline.assets.curation import TaskCategoryClassifier
    entry = {"metadata": {"file": "addons/sale/views/sale_view.xml", "file_type": "xml", "semantic_changes": []}}
    cat = TaskCategoryClassifier.classify(entry)
    assert cat == "declarative_config"

def t_decontam():
    from odoo_pipeline.assets.decontamination import DecontaminationPipeline
    p = DecontaminationPipeline({"decontamination": {"enabled": False}})
    result = p.check_entry({"output": "some code"})
    assert result["is_clean"] is True

def t_config():
    from odoo_pipeline.definitions import load_config
    config = load_config()
    assert "pipeline" in config
    assert config["pipeline"]["version"] == "2.0.0"


def run_all():
    """Run all smoke tests."""
    _run_test("Schema PipelineEntry", t_schema)
    _run_test("Filters apply_filters", t_filters)
    _run_test("Scorers calculate_quality_score", t_scorers)
    _run_test("Formatters FORMAT_REGISTRY", t_formatters)
    _run_test("Presidio scrub_entry", t_presidio)
    _run_test("BenchmarkStore clean check", t_benchmark)
    _run_test("EmbeddingService fallback", t_embedding)
    _run_test("MLflowTracker graceful", t_mlflow)
    _run_test("QualityValidator", t_quality)
    _run_test("MinHash dedup", t_dedup)
    _run_test("TaskCategoryClassifier", t_curation)
    _run_test("DecontaminationPipeline disabled", t_decontam)
    _run_test("Config loading", t_config)

    # ── Summary ──
    print(f"\n{'='*50}")
    print(f"Results: {tests_passed} passed, {tests_failed} failed")
    print(f"{'='*50}")
    return tests_failed


if __name__ == "__main__":
    failures = run_all()
    sys.exit(1 if failures > 0 else 0)

