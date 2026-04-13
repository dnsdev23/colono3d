"""Tests for the quality gate implementation."""

import numpy as np

from colrecon.quality.gate import QualityGate

def test_gate_rejects_blurry_image():
    # Constant gray image – variance is 0, should be rejected by blur threshold (default 100)
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    gate = QualityGate()
    decision = gate.evaluate(img)
    assert not decision.accepted
    assert decision.reason == "blur"

def test_gate_accepts_sharp_image():
    # Random noise image – high variance => pass blur, low specular, low contact.
    rng = np.random.default_rng(42)
    img = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    gate = QualityGate()
    decision = gate.evaluate(img)
    # With default thresholds, this should be accepted.
    assert decision.accepted
    assert decision.reason is None
