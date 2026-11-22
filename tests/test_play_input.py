"""CPU tests for the live-demo input state machine in ``gamewm.scripts.play``.

OpenCV ``waitKeyEx`` never reports key-up events (only keydown plus OS key-repeat), so
``play.py`` latches keydowns into the NEXT chunk's action mask (hold-to-act). These tests
pin the intended behaviour: a tap acts for one chunk then releases, a held key keeps its
movement bit, JUMP is momentary and never auto-repeats while held, simultaneous keys
combine, 'r' reset clears everything, and latching never regressed to XOR toggling.
"""

from gamewm.scripts.play import (
    ACTION,
    DOWN,
    HOLD_S,
    JUMP,
    JUMP_RELEASE_S,
    LEFT,
    RIGHT,
    UP,
    InputState,
    key_to_bit,
)

MOVE_ALL = LEFT | RIGHT | UP | DOWN | ACTION


def test_hold_window_in_expected_range():
    assert 0.25 <= HOLD_S <= 0.35
    assert 0.1 <= JUMP_RELEASE_S <= 0.4


def test_key_to_bit_mapping():
    assert key_to_bit(65361) == LEFT
    assert key_to_bit(65363) == RIGHT
    assert key_to_bit(65362) == UP
    assert key_to_bit(65364) == DOWN
    assert key_to_bit(32) == JUMP
    assert key_to_bit(ord("a")) == ACTION
    assert key_to_bit(ord("A")) == ACTION
    # non-action keys are handled before the mapping (quit / reset)
    assert key_to_bit(ord("r")) is None
    assert key_to_bit(ord("q")) is None
    assert key_to_bit(27) is None


def test_tap_left_one_chunk_then_released():
    inp = InputState()
    t0 = 100.0
    inp.keydown(LEFT, t0)
    # boundary right after the tap: LEFT is latched for the next chunk
    assert inp.next_mask(t0 + 0.10) == LEFT
    # past the hold window (no repeat keydowns): released, not stuck on
    assert inp.next_mask(t0 + HOLD_S + 0.01) == 0


def test_hold_left_repeats_keep_it_held():
    inp = InputState()
    # OS key-repeat: a keydown every 50 ms while the key is physically held
    for k in range(11):
        inp.keydown(LEFT, 0.05 * k)  # 0.0 .. 0.5
    last = 0.5
    assert inp.next_mask(last + 0.05) == LEFT
    assert inp.next_mask(last + HOLD_S - 0.01) == LEFT
    # repeats stopped -> released one hold window after the last keydown
    assert inp.next_mask(last + HOLD_S + 0.01) == 0


def test_tap_jump_one_chunk_not_repeated():
    inp = InputState()
    inp.keydown(JUMP, 0.0)
    assert inp.next_mask(0.05) == JUMP
    # already consumed: no JUMP on following chunks
    assert inp.next_mask(0.20) == 0
    assert inp.next_mask(0.40) == 0


def test_held_jump_does_not_auto_repeat():
    inp = InputState()
    # held space: key-repeat every 30 ms, no key-up event ever arrives
    for k in range(16):
        inp.keydown(JUMP, 0.03 * k)  # 0.0 .. 0.45
    assert inp.next_mask(0.10) == JUMP  # the press burst latches exactly once
    for boundary in (0.20, 0.32, 0.44, 0.60, 0.90):
        assert inp.next_mask(boundary) == 0


def test_jump_rearms_only_after_release_gap():
    inp = InputState()
    inp.keydown(JUMP, 0.0)
    assert inp.next_mask(0.05) == JUMP
    inp.keydown(JUMP, 0.20)  # auto-repeat of the same held press -> ignored
    assert inp.next_mask(0.30) == 0
    inp.keydown(JUMP, 0.60)  # new press after > JUMP_RELEASE_S quiet gap -> re-armed
    assert inp.next_mask(0.65) == JUMP


def test_simultaneous_keys_combine_bits():
    inp = InputState()
    for bit, t in ((LEFT, 0.00), (RIGHT, 0.005), (UP, 0.01), (DOWN, 0.02),
                   (ACTION, 0.03), (JUMP, 0.04)):
        inp.keydown(bit, t)
    assert inp.next_mask(0.10) == MOVE_ALL | JUMP
    # JUMP is momentary; movement bits stay held across chunks
    assert inp.next_mask(0.20) == MOVE_ALL
    assert inp.next_mask(0.20 + HOLD_S + 0.01) == 0


def test_reset_clears_state_and_rearms_jump():
    inp = InputState()
    inp.keydown(LEFT, 0.0)
    inp.keydown(JUMP, 0.0)
    inp.reset()
    assert inp.next_mask(0.05) == 0
    assert inp.next_mask(0.10) == 0
    # after reset a jump press is immediately accepted again
    inp.keydown(JUMP, 0.05)
    assert inp.next_mask(0.10) == JUMP


def test_no_toggle_regression():
    inp = InputState()
    inp.keydown(LEFT, 0.0)
    assert inp.next_mask(0.05) == LEFT
    # a second keydown for the same held key must NOT toggle the bit off
    inp.keydown(LEFT, 0.10)
    assert inp.next_mask(0.15) == LEFT
    # and it does release after the hold window, rather than staying stuck on
    assert inp.next_mask(0.10 + HOLD_S + 0.01) == 0
