"""Expected effect of each element on creep life, as committed in docs/protocol.md section 7."""

EXPECTED = {
    "Re": "+ (largest)", "W": "+", "Ta": "+", "Al": "+", "Mo": "+ (< W)",
    "Ti": "small", "Cr": "small or -", "Co": "small or -",
    "Al+Ti+Ta": "+", "Re+W+Mo": "+",
}


def ci_sign(low: float, high: float) -> str:
    """Where a 95% interval sits relative to zero."""
    if low > 0:
        return "positive"
    if high < 0:
        return "negative"
    return "includes 0"
