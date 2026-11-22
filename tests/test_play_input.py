"""CPU tests for the live-demo input state machine in ``gamewm.scripts.play``.

OpenCV ``waitKeyEx`` never reports key-up events (only keydown plus OS key-repeat), so
``play.py`` latches keydowns into the NEXT chunk's action mask (hold-to-act). These tests
pin the intended behaviour, including the two hard cases sol called out:

- a held key's first OS auto-repeat arrives ~500-660 ms after the initial keydown, i.e. a
  short quiet gap does NOT prove a new press: JUMP must not double-fire on that repeat, and
  a space key still held across an 'r' reset must not jump on the post-reset repeats either;
- a movement tap must never be dropped when the next chunk boundary lands more than the
  hold window after the keydown (slow inference): the tap is pending and applies to the
  next chunk regardless of elapsed time, then releases.
"""

from gamewm.scripts.play import (
    ACTION,
    DOWN,
    HOLD_S,
    JUMP,
    JUMP_REARM_S,
    LEFT,
    RIGHT,
    UP,
    InputState,
    key_to_bit,
)

MOVE_ALL = LEFT | RIGHT | UP | DOWN | ACTION


def test_hold_and_rearm_windows_in_expected_range():
    assert 0.25 <= HOLD_S <= 0.35
    # must exceed the OS initial-repeat delay (~500-660 ms), else held space double-jumps
    assert 0.9 <= JUMP_REARM_S <= 1.2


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


# ---------------------------------------------------------------- movement latching


def test_tap_left_one_chunk_then_released():
    inp = InputState()
    t0 = 100.0
    inp.keydown(LEFT, t0)
    # boundary right after the tap: LEFT is latched for the next chunk
    assert inp.next_mask(t0 + 0.10) == LEFT
    # past the hold window (no repeat keydowns): released, not stuck on
    assert inp.next_mask(t0 + HOLD_S + 0.01) == 0


def test_tap_left_not_dropped_by_late_chunk_boundary():
    # slow inference: the next chunk boundary is 310 ms after the tap, > HOLD_S
    inp = InputState()
    inp.keydown(LEFT, 0.0)
    assert inp.next_mask(0.31) == LEFT  # pending tap still applies to the next chunk
    # ... but it is consumed exactly once and does not persist beyond the hold window
    assert inp.next_mask(0.32) == 0
    assert inp.next_mask(0.62) == 0


def test_late_boundary_combines_pending_movement_and_jump():
    inp = InputState()
    inp.keydown(LEFT, 0.0)
    inp.keydown(JUMP, 0.0)
    inp.keydown(ACTION, 0.01)
    # boundary 310 ms after the tap: movement taps are pending, JUMP still pending
    assert inp.next_mask(0.31) == LEFT | ACTION | JUMP
    assert inp.next_mask(0.33) == 0
    assert inp.next_mask(0.65) == 0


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


def test_no_toggle_regression():
    inp = InputState()
    inp.keydown(LEFT, 0.0)
    assert inp.next_mask(0.05) == LEFT
    # a second keydown for the same held key must NOT toggle the bit off
    inp.keydown(LEFT, 0.10)
    assert inp.next_mask(0.15) == LEFT
    # and it does release after the hold window, rather than staying stuck on
    assert inp.next_mask(0.10 + HOLD_S + 0.01) == 0


# ------------------------------------------------------------------- jump latching


def test_tap_jump_one_chunk_not_repeated():
    inp = InputState()
    inp.keydown(JUMP, 0.0)
    assert inp.next_mask(0.05) == JUMP
    # already consumed: no JUMP on following chunks
    assert inp.next_mask(0.20) == 0
    assert inp.next_mask(0.40) == 0


def test_held_space_initial_os_repeat_does_not_jump_again():
    # Regression: OS initial repeat delay is ~500 ms, longer than a short hold window, so
    # the first repeat used to look like a new press -> mask sequence 4 -> 0 -> 4.
    inp = InputState()
    inp.keydown(JUMP, 0.0)
    masks = [inp.next_mask(0.05)]  # chunk sees JUMP
    inp.keydown(JUMP, 0.50)  # first OS auto-repeat of the SAME held press
    masks.append(inp.next_mask(0.52))
    for t in (0.53, 0.56, 0.59, 0.62, 0.65):  # repeats then arrive ~30 ms apart
        inp.keydown(JUMP, t)
    masks.append(inp.next_mask(0.70))
    masks.append(inp.next_mask(1.00))
    assert masks == [JUMP, 0, 0, 0]  # exactly one jump; never 4 -> 0 -> 4


def test_held_jump_repeats_never_auto_repeat():
    inp = InputState()
    inp.keydown(JUMP, 0.0)
    assert inp.next_mask(0.03) == JUMP  # the press burst latches exactly once
    for k in range(1, 16):  # still held: repeat keydowns every 30 ms
        inp.keydown(JUMP, 0.03 * k)
    for boundary in (0.20, 0.32, 0.44, 0.60, 0.90):
        assert inp.next_mask(boundary) == 0


def test_jump_rearms_only_after_long_quiet_gap():
    inp = InputState()
    inp.keydown(JUMP, 0.0)
    assert inp.next_mask(0.05) == JUMP
    inp.keydown(JUMP, 0.20)  # repeat within the re-arm window -> ignored
    assert inp.next_mask(0.30) == 0
    inp.keydown(JUMP, 1.60)  # quiet gap (1.4 s) > JUMP_REARM_S -> genuinely new press
    assert inp.next_mask(1.65) == JUMP
    assert inp.next_mask(1.80) == 0


# ---------------------------------------------------------------------- reset + keys


def test_reset_while_space_held_does_not_jump():
    inp = InputState()
    inp.keydown(JUMP, 0.0)
    assert inp.next_mask(0.05) == JUMP
    inp.reset(now=0.50)  # 'r' pressed while the space key is still held
    for t in (0.53, 0.56, 0.59, 0.62, 0.65):  # held key keeps auto-repeating
        inp.keydown(JUMP, t)
    assert inp.next_mask(0.70) == 0
    assert inp.next_mask(1.00) == 0
    assert inp.next_mask(1.50) == 0  # no late jump from the old held press


def test_reset_clears_state_and_new_press_jumps_again():
    inp = InputState()
    inp.keydown(LEFT, 0.0)
    inp.keydown(JUMP, 0.0)
    inp.reset(now=0.10)
    assert inp.next_mask(0.15) == 0  # all latches cleared by reset
    inp.keydown(JUMP, 0.13)  # post-reset repeat of the still-held key -> gated
    assert inp.next_mask(0.20) == 0
    inp.keydown(JUMP, 1.70)  # genuine new press after quiet gap > JUMP_REARM_S
    assert inp.next_mask(1.75) == JUMP  # exactly one momentary jump
    assert inp.next_mask(1.90) == 0


def test_simultaneous_keys_combine_bits():
    inp = InputState()
    for bit, t in ((LEFT, 0.00), (RIGHT, 0.005), (UP, 0.01), (DOWN, 0.02),
                   (ACTION, 0.03), (JUMP, 0.04)):
        inp.keydown(bit, t)
    assert inp.next_mask(0.10) == MOVE_ALL | JUMP
    # JUMP is momentary; movement bits stay held across chunks
    assert inp.next_mask(0.20) == MOVE_ALL
    assert inp.next_mask(0.20 + HOLD_S + 0.01) == 0
