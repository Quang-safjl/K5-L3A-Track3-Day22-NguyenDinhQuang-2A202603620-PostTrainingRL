"""Chạy: python -m pytest submission/stretch -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from patched_weak_verifier import patched_weak_verifier  # noqa: E402
from rlvr.verifiers import weak_verifier  # noqa: E402
from student_tests.test_reward_regression import NEW_EXPLOIT  # noqa: E402


def test_exploit_reproduces_on_weak():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0


def test_patch_blocks_exploit():
    assert patched_weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 0.0
    assert patched_weak_verifier("Đáp số: 12⁠", "12") == 0.0
    assert patched_weak_verifier("﻿Đáp số: 12", "12") == 0.0


def test_patch_keeps_correct_answers():
    assert patched_weak_verifier("Tính 7 + 5.\nĐáp số: 12\n\n", "12") == 1.0
    assert patched_weak_verifier("48 - 72 = -24\nĐáp số: -24", "-24") == 1.0
    assert patched_weak_verifier("Đáp số: 13", "12") == 0.0
