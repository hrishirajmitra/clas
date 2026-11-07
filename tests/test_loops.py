from steer.loops import loop_onset


def test_plain_text_has_no_loop():
    assert loop_onset("The canal was opened in 1869 and links two seas. " * 2) is None
    assert loop_onset("x" * 50) is None  # too short to count


def test_repeating_tail_is_found_where_it_starts():
    head = "An answer."
    assert loop_onset(head + " abc def" * 20) == len(head)
    assert loop_onset("x" * 150) == 0


def test_long_units_need_four_repetitions():
    unit = "".join(chr(ord("a") + i % 26) for i in range(55)) + ". "
    assert loop_onset("Start. " + unit * 3) is None
    assert loop_onset("Start. " + unit * 4) is not None
