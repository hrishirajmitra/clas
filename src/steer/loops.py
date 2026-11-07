"""Detect answers that end in a repeating tail."""


def loop_onset(text: str, max_period: int = 120, min_reps: int = 4, min_span: int = 100):
    """Character index where the repeating tail of `text` begins, or None if there is none.

    The tail must repeat a unit of up to `max_period` characters at least `min_reps` times
    over at least `min_span` characters.
    """
    n, best = len(text), None
    for period in range(1, max_period + 1):
        i = n - period - 1
        while i >= 0 and text[i] == text[i + period]:
            i -= 1
        if n - (i + 1) >= max(min_reps * period, min_span) and (best is None or i + 1 < best):
            best = i + 1
    return best
