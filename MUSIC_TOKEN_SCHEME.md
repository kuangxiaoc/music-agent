# Current Music Token Scheme

This document describes the current symbolic music representation used in the agent composer codebase.

The short version is:

- the LLM does **not** use REMI
- the LLM reads and writes a **bar-based text DSL**
- that DSL is parsed into `NoteEvent`
- `NoteEvent` is compiled into the scorer's **dual pianoroll**
- MIDI is exported from the pianoroll

## 1. Representation Stack

The current stack is:

1. **LLM-facing symbolic text**
2. **`NoteEvent` / `TimedNoteEvent`**
3. **dual pianoroll tensor**
4. **MIDI export**

So the canonical symbolic format is the bar-based DSL, and the canonical execution format is the dual pianoroll used by the scorer.

## 2. Core Time Grid

- Time signature assumption: `4/4`
- Resolution: `16th-note grid`
- Frames per bar: `16`
- Default phrase length: `8` bars

Constants in code:

- `FRAMES_PER_BAR = 16`
- `DEFAULT_BARS = 8`

## 3. LLM-Facing Music DSL

The model outputs music in this format:

```text
BAR 1
P0: C3/8 E3/8 G3/8
P8: G2/8 D3/8

BAR 2
P0: A2/8 E3/8 A3/8
P8: E2/8 B2/8

BAR 3
EMPTY
```

### Meaning

- `BAR n` starts a new bar
- `P0` to `P15` are onset positions within the bar
- `C3/8` means:
  - pitch `C3`
  - duration `8` sixteenth-note steps
- multiple notes on one `P...` line start together as a chord
- `EMPTY` means no note starts in that bar

## 4. Grammar Rules

Current parser constraints:

- exactly `8` bars in v1
- bars must appear once, in order: `BAR 1` ... `BAR 8`
- positions must be `P0` ... `P15`
- one position line may appear only once per bar
- note token format is `PitchName/Duration`
- pitch names use sharps only, for example:
  - `C4`
  - `F#3`
- durations must be integers from `1` to `16`
- no Markdown code fences
- no free-form prose outside bar blocks
- no repeated same pitch on one position line
- no note may cross a bar boundary

### Example of invalid output

```text
BAR 1
P0: C2/8 C2/8
```

Invalid because the same pitch is repeated on one onset line.

## 5. Pitch Range

Supported piano range:

- MIDI `21..108`
- roughly `A0..C8`

Preferred accompaniment range for validation:

- lower bound: `C2`
- upper bound: `C6`

This preferred range is a regeneration rule, not the full parser range.

## 6. Symbolic Data Structures

### `NoteEvent`

This is the main parsed symbolic object:

```python
@dataclass(frozen=True)
class NoteEvent:
    bar: int
    position: int
    pitch_name: str
    midi_pitch: int
    duration: int
```

Derived properties:

- `start_frame = (bar - 1) * 16 + position`
- `end_frame = start_frame + duration`
- `crosses_bar = position + duration > 16`

### `TimedNoteEvent`

This is the normalized compiled form:

```python
@dataclass(frozen=True)
class TimedNoteEvent:
    start_frame: int
    end_frame: int
    pitch_idx: int
    bar: int
    position: int
    midi_pitch: int
    duration: int
```

Where:

- `pitch_idx = midi_pitch - 21`
- pianoroll pitch axis size is `88`

## 7. Dual Pianoroll Format

The scorer consumes a dual-channel pianoroll:

- shape: `(2, T, 88)`
- for the default 8-bar setup: `(2, 128, 88)`

Channel meaning:

- channel `0`: note state / sustain
- channel `1`: note onset

Compilation rule for each note:

- `tensor[1, start_frame, pitch_idx] = 1.0`
- `tensor[0, start_frame:end_frame, pitch_idx] = 1.0`

Values are binary in the current workflow.

## 8. Reverse Conversion

The current system also supports:

- `tensor -> TimedNoteEvent`
- `TimedNoteEvent -> DSL text`

This is used to:

- turn melody MIDI into the same DSL shown to the LLM
- inspect or debug generated accompaniment

## 9. Validation Rules

Validation currently checks:

- bar range is valid
- position range is valid
- duration range is valid
- pitch range is within supported piano keys
- no cross-bar notes
- no duplicate onset for the same pitch at the same frame
- no overlapping sustain for the same pitch

### Regeneration / warning thresholds

Current workflow thresholds:

- hard minimum onsets: `10`
- preferred minimum onsets: `20`
- maximum empty bars: `2`

Meaning:

- below `10` onsets: regenerate
- below `20` onsets: warning only
- more than `2` empty bars: regenerate

## 10. Repair Layer

Before validation/scoring, the workflow applies conservative repairs:

1. **duplicate same-pitch removal**
   - if a line repeats the same pitch, keep one version
   - if duplicate durations differ, keep the longer one

2. **same-pitch overlap trimming**
   - if the same pitch restarts before its earlier note ends,
     the earlier note is shortened to stop before the later onset

This is meant to rescue small formatting mistakes, not rewrite the harmony.

## 11. Example End-to-End Flow

### Melody side

```text
melody MIDI
-> melody dual pianoroll
-> melody DSL text
-> prompt to LLM
```

### Accompaniment side

```text
LLM accompaniment DSL
-> NoteEvent
-> repair
-> validation
-> dual pianoroll
-> scorer
-> MIDI export
```

## 12. What This Scheme Is Not

The current system does **not** use:

- REMI tokens as the main runtime format
- velocity in the symbolic DSL
- ties
- explicit cross-bar sustain
- tuplets or swing notation
- multi-track symbolic arrangement inside the DSL

It is intentionally narrow so the model can produce valid accompaniment more reliably.

## 13. Practical Interpretation

Although we call this a "token scheme," in the current code it is really a **structured symbolic text scheme** rather than a learned tokenizer vocabulary.

So when discussing the current representation, the most accurate wording is:

- **LLM token/interface format**: bar-based symbolic DSL
- **symbolic object format**: `NoteEvent`
- **scoring format**: dual pianoroll

## 14. Relevant Code

Main implementation lives in:

- [symbolic_music.py](/Users/ruiguo/PycharmProjects/aimusic_2026/agent_composer/symbolic_music.py)
- [workflow.py](/Users/ruiguo/PycharmProjects/aimusic_2026/agent_composer/workflow.py)
- [scorer.py](/Users/ruiguo/PycharmProjects/aimusic_2026/agent_composer/student_match_scorer/mel_acc_student/scorer.py)
