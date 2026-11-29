# Multimodal HMI Warning Test Bench

![CI](../../actions/workflows/ci.yml/badge.svg)

A small, self-contained version of **automated verification of visual + acoustic
vehicle HMI warnings on a HiL bench**: the bench watches the instrument cluster
(camera) and listens to the cabin (microphone), recognises warning symbols, reads
the display message, detects and classifies warning chimes, measures
image-to-sound latency, and produces **requirement-based PASS/FAIL verdicts** with
a reason for every failure.

Because there is no real cluster here, a generator produces synthetic test
scenarios (cluster video + cabin audio) with **known ground truth and injected
faults**. That makes it possible to measure not only verdicts but how
accurate the bench itself is.

## Problem

When a warning is triggered (e.g. *brake fluid low* on CAN), the HMI specification
requires that, within a tolerance:

| Modality | Expectation | Bench technique |
|---|---|---|
| Telltale | the correct pictogram appears | multi-scale template matching (OpenCV) |
| Message | the display text contains e.g. "Bremsflüssigkeit" | OCR (RapidOCR / ONNX) on the message area |
| Chime | the correct tone pattern sounds | STFT band energy + onset detection (librosa), frequency/pulse classifier |
| Sync | the chime starts ≤ 200 ms after the symbol | event matching + latency measurement |

Testing this by hand (watching and listening) is slow, subjective and impossible
to repeat thousands of times. This project automates the full chain from
raw video and audio to a verdict.

## Architecture

```mermaid
flowchart LR
    subgraph GEN["data_gen (simulated HMI / HiL)"]
        S[Scenario plan<br/>warning x fault, randomised] --> V[Cluster renderer + sync flashes<br/>MP4 25 fps, camera clock]
        S --> A[Chime + cabin noise + sync clicks<br/>WAV 16 kHz, offset + drifting audio clock]
        S --> GT[(ground truth JSON)]
    end
    subgraph BENCH["test bench (sees only MP4 + WAV)"]
        V --> SYM[visual.symbols<br/>template matching]
        V --> OCR[visual.ocr<br/>RapidOCR on message ROI]
        SYM --> VE[visual events<br/>onset / offset]
        OCR --> VE
        A --> AC[acoustic.detector<br/>band energy + onsets<br/>chime classifier]
        V --> CLK[av_clock<br/>flash vs click onsets<br/>offset + drift fit]
        A --> CLK
        AC --> AE[acoustic events<br/>mapped to video time]
        CLK --> AE
        VE --> SY[sync<br/>pairing + latency]
        AE --> SY
        SY --> EV[requirements evaluator]
        VE --> EV
        AE --> EV
        REQ[(config/requirements.yaml)] --> EV
    end
    EV --> R[runner + report<br/>MD / HTML, plots]
    GT --> R
```

| Module | Responsibility |
|---|---|
| `spec.py` | HMI spec shared by simulator and bench: warning catalogue, tone catalogue, display layout/ROIs |
| `data_gen/` | drawn pictograms (brake, oil, seatbelt, battery; generic, no brand logos), cluster frames with German messages, chimes over cabin noise, fault injection, ground-truth JSON |
| `visual/` | brightness-channel template matching over 7 scales with confidence threshold; text line localisation + RapidOCR recogniser; change-gated detection (OCR re-runs only when the ROI changes); debounced per-frame → event conversion |
| `acoustic/` | STFT energy in 400–3000 Hz above the noise floor → tonal segments; librosa spectral-flux onsets confirm a sharp attack; -3 dB onset refinement; classification by dominant frequency, pulse count and pulse length |
| `av_clock.py` | camera/microphone clock alignment: sub-frame flash onsets and sample-accurate click onsets at start and end of each recording give offset + drift; acoustic events are mapped to the video timeline before latency checks |
| `sync.py` | one-to-one pairing of visual and acoustic onsets, latency, tolerance |
| `requirements.py` | YAML requirement catalogue; each requirement = 4 independent checks (symbol, text, chime, latency) → PASS/FAIL + reason |
| `runner.py`, `report.py`, `plotting.py`, `cli.py` | campaign orchestration, metrics vs. ground truth, Markdown/HTML report, timeline plots |

### Requirements

```yaml
- id: REQ-BRAKE-01
  title: Low brake fluid warning (symbol, message, double high chime, sync)
  trigger: brake_fluid_low
  symbol: brake
  text_contains: Bremsflüssigkeit
  chime: double_high
  max_latency_ms: 200
```

| Chime | Frequency | Pattern | Used by |
|---|---|---|---|
| `double_high` | 2000 Hz | 2 x 150 ms | brake fluid |
| `single_low` | 700 Hz | 1 x 400 ms | oil pressure |
| `triple_mid` | 1200 Hz | 3 x 100 ms | seatbelt |
| `double_low` | 700 Hz | 2 x 150 ms | battery (same pitch as oil: only the pulse pattern separates them) |

### Injected faults and how they must be caught

| Fault | What the simulated HMI does wrong | Checks that must fail |
|---|---|---|
| `missing_chime` | no tone | chime, latency |
| `wrong_chime` | tone of another warning | chime |
| `delayed_chime` | tone 400–800 ms after the symbol | latency |
| `wrong_text` | message of another warning | text |
| `missing_symbol` | message without pictogram | symbol, latency |

## How to run

Windows, Python 3.12:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps

# generate + evaluate 240 randomised scenarios, write reports/report.{md,html} and reports/plots/*.png
.venv\Scripts\python -m hmi_testbench run --scenarios 240 --seed 42

# tests (unit + end-to-end fault injection)
.venv\Scripts\python -m pytest -q
```

Options: `--requirements`, `--data-dir` (default `data/scenarios`), `--report-dir`
(default `reports`), `--no-plots`, `--max-clock-offset-ms` / `--max-clock-drift-ppm`
(simulated camera/microphone clock error, default ±300 ms / ±500 ppm) and
`--no-calibration`.

Robustness benchmarks (write Markdown + PNG to `reports/bench/`):

```powershell
.venv\Scripts\python -m hmi_testbench bench clock     # A/V clock offset/drift sweep
``` The exit code is non-zero if any verdict disagrees
with ground truth, so the command can gate CI.

## Results

Endurance run from `python -m hmi_testbench run --scenarios 240 --seed 42`: 10 blocks of
24 scenarios. Each block covers all 4 warnings x 6 fault conditions with randomised onset,
display duration, chime latency, symbol scale (±15 %) and position (±12 px), and cabin-noise
level. Windows laptop CPU, no GPU.

| Metric | Result |
|---|---|
| Verdict agreement with ground truth | **100 % (240/240)** |
| Diagnosis agreement (exact set of failing checks) | **100 % (240/240)** |
| Missed faults (false PASS) / false alarms (false FAIL) | 0 / 0 |
| Symbol recognition (shown / correctly absent) | 200/200 / 40/40 |
| Symbol onset error | 0 ms (frame-exact) |
| OCR exact message match (umlaut-folded) | 240/240, 3.0 OCR calls per scenario |
| Chime classification (played / correctly absent) | 200/200 / 40/40 |
| Chime onset error (mean / max) | 2.6 / 3.0 ms |
| Latency measurement error vs truth (mean / max) | 2.6 / 3.0 ms |
| Analysis time per scenario (video + audio + evaluation) | 0.4 s mean, 1.7 s max (first scenario loads the OCR model) |
| Total wall time incl. generation and plots | 620 s |

| Injected fault | Scenarios | Correct verdict | Correct diagnosis |
|---|---|---|---|
| none | 40 | 40/40 PASS | 40/40 |
| missing_chime | 40 | 40/40 FAIL | 40/40 (chime, latency) |
| wrong_chime | 40 | 40/40 FAIL | 40/40 (chime) |
| delayed_chime | 40 | 40/40 FAIL | 40/40 (latency) |
| wrong_text | 40 | 40/40 FAIL | 40/40 (text) |
| missing_symbol | 40 | 40/40 FAIL | 40/40 (symbol, latency) |

Measured latency without a delay fault: mean 84.7 ms, P95 143.8 ms, max 151.5 ms
(limit 200 ms). With the `delayed_chime` fault: 404–800 ms, so every delayed chime
was flagged.

Example report row and timeline plot (waveform, spectrogram with detected pulses,
detected symbol/message/chime events vs. ground-truth outlines, measured latency):

> `S011 | brake_fluid_low | delayed_chime | REQ-BRAKE-01 | FAIL | latency: 577 ms exceeds ±200 ms`

![Example timeline: delayed chime caught by REQ-BRAKE-01](docs/images/example_timeline.png)

The full report (`reports/report.md` / `.html`) also contains requirement coverage,
the per-block endurance table, a latency histogram and one linked plot per scenario.

### Design notes from building it

- **OCR in about 20 ms instead of about 2 s:** running the full RapidOCR detector on
  each frame was too slow. The message line is localised by thresholding the ROI and
  only the recogniser runs on the tight crop. A change gate (fraction of changed
  pixels) skips OCR and template matching on unchanged frames, leaving 3 OCR calls
  per 100-frame scenario.
- **Onset accuracy:** threshold crossing on the band energy is biased by the analysis
  window. Refining to the -3 dB point of the rising edge (where the centred window is
  half covered by the tone) gives a 2.6 ± 0.2 ms bias. librosa's `onset_strength`
  must be given the real `n_fft`: with its default (2048), the envelope was shifted by
  64 ms and about 20 % of pulses were rejected.
- **Pulse pattern matters:** `single_low` and `double_low` share the same pitch, so
  classifying on frequency alone would miss a wrong-chime fault between oil and battery.

## Robustness & real-bench effects

### 1. A/V clock calibration

On a real bench, camera and audio interface have independent clocks. The generator
now puts every sound on an audio clock `t_audio = offset + (1 + drift) · t_video`
and brackets each scenario with sync markers: a white display flash plus a 2 ms
broadband click at ~0.4 s and ~4.5 s.

- **Video:** the flash onset is measured with sub-frame resolution. The simulated
  camera integrates light over the frame period, so the first flash frame's
  brightness fraction says how late in the frame the flash started.
- **Audio:** the click onset comes from a > 6 kHz high-pass envelope, which sits above
  every chime harmonic.
- **Fit:** the two marker pairs give offset and drift, and acoustic events are mapped
  onto the video timeline before the latency check.

`python -m hmi_testbench bench clock`: offsets -300…+300 ms × drifts -500/0/+500 ppm ×
{no fault, delayed chime} = 42 scenarios, each evaluated with and without calibration:

| | No calibration | Calibrated |
|---|---|---|
| Correct verdict + diagnosis | 76.2 % (32/42) | **100 % (42/42)** |
| Latency error at ±300 ms offset (mean) | 297.5 / 302.6 ms | 2.8 / 2.5 ms |

| Clock estimate | Mean error | Max error |
|---|---|---|
| Offset | 0.31 ms | 1.34 ms |
| Drift | 89 ppm | 342 ppm |

![Verdict accuracy vs. clock offset](docs/images/clock_sweep.png)

How it fails without calibration: positive offsets make nominal chimes look late
(false FAIL); negative offsets make delayed chimes look on time (missed fault, e.g.
a 420 ms delay at -300 ms offset measures 120 ms and passes).

Caveat on drift: the markers are only about 4.1 s apart, so 1 ms of onset error
already equals about 250 ppm. The drift estimate is therefore coarse, but the time
correction it produces is accurate to about 1 ms within the recording. Measuring drift
properly needs longer recordings or periodic markers. Over 4 s even 500 ppm is only
2 ms, so the offset dominates here.

## Limitations

- **Synthetic data is easy data.** Frames are rendered at a fixed layout with mild
  noise and MP4 compression. There is no camera perspective, moiré, glare, exposure
  flicker or rolling shutter, and the audio has no room acoustics or speech. The 100 %
  figures show that the *pipeline and the verdict logic* are correct; they say little
  about robustness on a real bench.
- **Templates come from the same drawing code as the display.** A real bench would use
  reference images from the HMI spec and would have to handle anti-aliasing,
  dimming and colour shifts of the actual panel.
- **ROIs are fixed** (camera calibration assumed). Dynamic layouts or pop-up
  positions would need a detector stage.
- **OCR without umlauts.** The stock RapidOCR recogniser reads "ü" as "u", so text is
  compared after umlaut folding with a fuzzy threshold. That cannot tell
  "Öl" from "Ol".
- **Rule-based chime classifier.** It matches the tone catalogue by pitch, pulse
  count and pulse length. Overlapping chimes, music, or chimes with complex timbre
  are out of scope.
- **Timing resolution:** the visual onset is quantised to the frame period (40 ms at
  25 fps). In the synthetic data symbols switch exactly on frame boundaries, which a
  real display/camera pair does not guarantee.
- One warning per scenario. No warning priority or arbitration between
  simultaneous warnings.

## Next steps

- **Trained CNN for symbols**: a small classifier (e.g. MobileNet/ResNet-18
  fine-tuned on bench captures with augmentation) instead of template matching, to
  cope with perspective, glare and panel colour shifts; keep template matching as
  a cross-check.
- **Mel-spectrogram classifier** for chimes (small CNN or gradient boosting on
  log-mel features) trained on recorded cabin audio with speech/music/road noise.
- **ECU-TEST integration** via its Python API: wrap `analyze_scenario` as a
  test-step utility so stimuli (CAN/LIN signals) come from the ECU-TEST package and
  the PASS/FAIL checks are written into the ECU-TEST report / test management.
- **Real HiL capture**: a hardware-synchronised camera (≥ 60 fps) and measurement
  microphone with a common timestamp source, plus a calibration step for ROIs and
  audio latency, and a real-time mode that evaluates during the stimulus.
- Warning arbitration requirements (priority, sequencing, repetition, mute).
