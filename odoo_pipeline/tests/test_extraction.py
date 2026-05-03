"""
Test Suite — Extraction Stage
"""

import pytest
from odoo_pipeline.assets.extraction import (
    get_commit_type, clean_commit_message, extract_module_name,
    detect_semantic_changes, calculate_complexity, build_instruction,
    extract_issue_numbers,
)
from odoo_pipeline.schemas.entry_schema import CommitType


def test_get_commit_type_fix():
    assert get_commit_type("[FIX] sale: correct total") == CommitType.FIX

def test_get_commit_type_imp():
    assert get_commit_type("[IMP] account: optimize query") == CommitType.IMP

def test_get_commit_type_add():
    assert get_commit_type("[ADD] stock: new report") == CommitType.ADD

def test_get_commit_type_other():
    assert get_commit_type("misc update") == CommitType.OTHER


def test_clean_commit_message():
    assert clean_commit_message("[FIX] sale: correct total") == "sale: correct total"
    assert clean_commit_message("[IMP] [REF] account: refactor") == "account: refactor"


def test_extract_module_name():
    assert extract_module_name("addons/sale/models/sale_order.py") == "sale"
    assert extract_module_name("addons/account/views/account_view.xml") == "account"
    assert extract_module_name("base/models/res_partner.py") == "base"


def test_detect_semantic_changes():
    diff = "+    total = fields.Float()\n+    def _compute_total(self):"
    changes = detect_semantic_changes(diff)
    assert "field_added" in changes
    assert "compute_added" in changes


def test_calculate_complexity():
    diff = "def foo():\n    if x:\n        for i in y:\n            pass"
    score = calculate_complexity(diff)
    assert score >= 3  # def(2) + if(1) + for(1)


def test_build_instruction():
    instr = build_instruction(CommitType.FIX, "sale", "correct total", "18.0", ".py")
    assert "Fix" in instr
    assert "sale" in instr
    assert "Python" in instr


def test_extract_issue_numbers():
    assert extract_issue_numbers("Fix #12345 and bug #67890") == ["12345", "67890"]
    assert extract_issue_numbers("no issues here") == []
