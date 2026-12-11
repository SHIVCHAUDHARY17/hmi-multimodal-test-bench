# Multimodal HMI Warning Test Bench

![CI](../../actions/workflows/ci.yml/badge.svg)

A small, self-contained version of **automated verification of visual + acoustic
vehicle HMI warnings on a HiL bench**: the bench watches the instrument cluster
(camera) and listens to the cabin (microphone), recognises warning symbols, reads
the display message, detects and classifies warning chimes, measures
image-to-sound latency, and produces **requirement-based PASS/FAIL verdicts** with
a reason for every failure.

<p align="center">
  <img src="docs/images/example_timeline.png" width="80%" alt="Delayed chime caught by the bench">
  <br><sub>The bench catches a delayed chime: 763 ms after the warning symbol, limit 200 ms → FAIL with reason</sub>
</p>

| Result (48 randomized scenarios: 4 warnings × 6 fault conditions) | Value |
|---|:---:|
| Correct verdict and diagnosis | **48 / 48** |
| Missed faults / false alarms | **0 / 0** |
| Mean chime-latency measurement error | **2.4 ms** |
| Correct verdicts with vs. without A/V clock calibration | **100 %** vs. 76 % |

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
        S[Scenario plan<br/>warning x fault, randomised] --> DSP[Cluster renderer<br/>fiducials + sync flashes]
        DSP --> CAM[camera model<br/>perspective, blur, glare,<br/>exposure, noise, moire]
        CAM --> V[MP4 25 fps<br/>camera clock]
        S --> A[Chime + cabin noise + sync clicks<br/>WAV 16 kHz, offset + drifting audio clock]
        S --> GT[(ground truth JSON)]
    end
    subgraph BENCH["test bench (sees only MP4 + WAV)"]
        V --> RECT[visual.rectify<br/>ArUco fiducials -> homography]
        RECT --> SYM[visual.symbols<br/>template matching]
        RECT --> OCR[visual.ocr<br/>top-hat line localisation<br/>+ RapidOCR]
        SYM --> VE[visual events<br/>onset / offset]
        OCR --> VE
        A --> AC[acoustic.detector<br/>band energy + onsets<br/>rule classifier]
        CNN[acoustic.cnn<br/>log-mel CNN, ONNX] -. --classifier cnn .-> AC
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
| `data_gen/` | drawn pictograms (brake, oil, seatbelt, battery; generic, no brand logos), cluster frames with German messages and corner fiducials, bench-camera degradation model (`camera.py`, severities 0-3), chimes over cabin noise, fault injection, ground-truth JSON |
| `visual/` | fiducial-based rectification (`rectify.py`: ArUco corners -> RANSAC homography, averaged and locked for a rigid camera); brightness-channel template matching over 7 scales with confidence threshold; text line localisation + RapidOCR recogniser; change-gated detection (OCR re-runs only when the ROI changes); debounced per-frame → event conversion |
| `acoustic/` | STFT energy in 400–3000 Hz above the noise floor → tonal segments; librosa spectral-flux onsets confirm a sharp attack; -3 dB onset refinement; classification by dominant frequency, pulse count and pulse length |
| `acoustic/cnn.py`, `features.py`, `augment.py`, `ml/` | optional learned chime classifier: log-mel CNN trained in PyTorch on augmented synthetic chimes (`ml/train_chime_cnn.py`), shipped as ONNX and run with onnxruntime; relabels the events found by the DSP detector |
| `benchmarks/` | robustness benchmarks behind `python -m hmi_testbench bench clock\|chime\|camera` |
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

# generate + evaluate 48 randomised scenarios, write reports/report.{md,html} and reports/plots/*.png
.venv\Scripts\python -m hmi_testbench run --scenarios 48 --seed 42 --camera-severity 1

# tests (unit + end-to-end fault injection)
.venv\Scripts\python -m pytest -q
```

Options: `--requirements`, `--data-dir` (default `data/scenarios`), `--report-dir`
(default `reports`), `--no-plots`, `--max-clock-offset-ms` / `--max-clock-drift-ppm`
(simulated camera/microphone clock error, default ±300 ms / ±500 ppm),
`--no-calibration`, `--classifier rule|cnn`, `--camera-severity 0..3` and `--no-rectify`.
The exit code is non-zero if any verdict disagrees with ground truth, so the command
can gate CI.

Robustness benchmarks (write Markdown + PNG to `reports/bench/`):

```powershell
.venv\Scripts\python -m hmi_testbench bench clock     # A/V clock offset/drift sweep
.venv\Scripts\python -m hmi_testbench bench chime     # rule-based vs CNN chime classifier
.venv\Scripts\python -m hmi_testbench bench camera    # symbol/OCR accuracy vs camera degradation
```

Retraining the chime CNN (optional, CPU-only PyTorch, about 2 min):

```powershell
.venv\Scripts\python -m pip install -r requirements-ml.txt
.venv\Scripts\python -m hmi_testbench.ml.train_chime_cnn   # writes src/hmi_testbench/acoustic/models/chime_cnn.{onnx,json,pt}
```

## Results

Campaign from `python -m hmi_testbench run --scenarios 48 --seed 42 --camera-severity 1`:
2 blocks of 24 scenarios. Each block covers all 4 warnings × 6 fault conditions with
randomised onset, display duration, chime latency, symbol scale (±15 %) and position
(±12 px), and cabin-noise level, plus real-bench effects:

- a random audio/video clock offset (±300 ms) and drift (±500 ppm), corrected by sync-marker calibration;
- a mildly degraded camera (severity 1), corrected by fiducial rectification.

Rule-based chime classifier. Windows laptop CPU, no GPU.

| Metric | Result |
|---|---|
| Verdict agreement with ground truth | **100 % (48/48)** |
| Diagnosis agreement (exact set of failing checks) | **100 % (48/48)** |
| Missed faults (false PASS) / false alarms (false FAIL) / errors | 0 / 0 / 0 |
| Symbol recognition (shown / correctly absent) | 40/40 / 8/8 |
| Symbol onset error | 0 ms (frame-exact) |
| OCR exact message match (umlaut-folded) | 48/48, 3.4 OCR calls per scenario |
| Chime classification (played / correctly absent) | 40/40 / 8/8 |
| Chime onset error after clock correction (mean / max) | 2.5 / 3.9 ms |
| Latency measurement error vs truth (mean / max) | 2.4 / 3.4 ms |
| A/V clock offset estimate error (mean / max) | 0.64 / 1.87 ms |
| A/V clock drift estimate error (mean / max) | 193 / 621 ppm (coarse over a 4 s marker span, see below) |
| Analysis time per scenario (rectification + video + audio + evaluation) | 1.3 s mean, 3.2 s max (first scenario loads the OCR model) |
| Total wall time incl. generation and plots | 358 s |

| Injected fault | Scenarios | Correct verdict | Correct diagnosis |
|---|---|---|---|
| none | 8 | 8/8 PASS | 8/8 |
| missing_chime | 8 | 8/8 FAIL | 8/8 (chime, latency) |
| wrong_chime | 8 | 8/8 FAIL | 8/8 (chime) |
| delayed_chime | 8 | 8/8 FAIL | 8/8 (latency) |
| wrong_text | 8 | 8/8 FAIL | 8/8 (text) |
| missing_symbol | 8 | 8/8 FAIL | 8/8 (symbol, latency) |

Measured latency without a delay fault: mean 78.5 ms, P95 146.8 ms, max 151.8 ms
(limit 200 ms). With the `delayed_chime` fault: 404–782 ms, so every delayed chime
was flagged.

Example report row and timeline plot. It shows the waveform and spectrogram mapped
onto the video timeline (sync clicks visible at about 0.4 s and 4.5 s), the detected
pulses, detected symbol/message/chime events vs. ground-truth outlines, and the
measured latency:

> `S011 | brake_fluid_low | delayed_chime | REQ-BRAKE-01 | FAIL | latency: 763 ms exceeds ±200 ms`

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
| Offset | 0.31 ms | 1.35 ms |
| Drift | 89 ppm | 341 ppm |

![Verdict accuracy vs. clock offset](docs/images/clock_sweep.png)

How it fails without calibration: positive offsets make nominal chimes look late
(false FAIL); negative offsets make delayed chimes look on time (missed fault, e.g.
a 420 ms delay at -300 ms offset measures 120 ms and passes).

Caveat on drift: the markers are only about 4.1 s apart, so 1 ms of onset error
already equals about 250 ppm. The drift estimate is therefore coarse, but the time
correction it produces is accurate to about 1 ms within the recording. Measuring drift
properly needs longer recordings or periodic markers. Over 4 s even 500 ppm is only
2 ms, so the offset dominates here.

### 2. Learned chime classifier (CNN) vs. rule-based

A small CNN (3 conv blocks, 4 × 7 pooled frequency-time grid, 5 classes: 4 chimes +
"none") on 64-band log-mel windows of 1 s.

- **Training data:** 5 000 synthetic windows with augmentation: cabin noise (random
  share of broadband pink noise) at SNR -5…20 dB, synthetic room reverb RT60 ≤ 0.4 s,
  random speaker EQ ±6 dB with a 150–500 Hz roll-off, pitch drift ±3 %, pulse-timing
  jitter ±10 %, random gain.
- **Training:** fixed seed, 6 epochs, **131 s on a laptop CPU**, 100 % validation
  accuracy.
- **Deployment:** exported to ONNX (445 kB) and run with onnxruntime
  (`--classifier cnn`). PyTorch is only needed for training (`requirements-ml.txt`,
  separate CI job).

`python -m hmi_testbench bench chime` uses a different seed from training: 200 windows
per point and the 4 chime classes. "Rule" runs the full DSP detector + classifier on
the window.

| SNR | Rule, clean channel | CNN, clean channel | Rule, reverb + EQ + drift | CNN, reverb + EQ + drift |
|---|---|---|---|---|
| +20 dB | 100 % | 100 % | 81 % | 100 % |
| +10 dB | 100 % | 100 % | 82 % | 100 % |
| +5 dB | 90 % | 100 % | 74 % | 100 % |
| 0 dB | 2 % | 100 % | 26 % | 100 % |
| -5 dB | 0 % | 100 % | 0 % | 100 % |
| -10 dB (outside training) | 0 % | 88 % | 0 % | 96 % |

![Chime classification accuracy vs. SNR](docs/images/chime_snr_sweep.png)

| Held-out condition | Rule-based | CNN |
|---|---|---|
| Strong reverb, RT60 0.6–1.0 s (train ≤ 0.4 s) | 17.0 % | 98.5 % |
| Pitch drift ±6 % (train ±3 %) | 60.0 % | 100 % |
| Telephone-band speaker 300–3400 Hz, ±10 dB EQ | 60.0 % | 100 % |
| SNR -15…-10 dB (train ≥ -5 dB) | 0 % | 73.0 % |
| Noise only → "no chime" | 100 % | 100 % |
| **Off-spec tone, 0.8 × pitch → must be rejected** | **100 %** | **0.5 %** |
| **Off-spec tone, 1.25 × pitch → must be rejected** | **100 %** | **0 %** |

Where each one wins:

- **The CNN wins on robustness.** Reverb smears the pulse gaps, which breaks the rule
  classifier's pulse count. Broadband noise in the 400–3000 Hz band pushes the chime
  below the fixed +12 dB detection threshold from about 0 dB SNR. The CNN copes with
  both and still reaches 73 % accuracy 5–10 dB below its training range.
- **The rules win where a test bench needs them most.** A rule-based classifier is a
  direct encoding of the tone specification. It **rejects a mistuned tone**, so a
  faulty tone generator is reported as FAIL. The closed-set CNN maps the same tone onto
  the nearest class and would **pass the fault** (0–0.5 % rejection). The rules also
  need no training data, explain every decision (frequency, pulse count, pulse length),
  and pick up a new tone by editing the catalogue instead of retraining.
- **What the CNN does not do:** in the pipeline it only relabels events. Detection and
  the onset timing used for the latency check stay with the DSP detector, so at very
  low SNR, where the detector finds nothing, `--classifier cnn` does not help. Both
  results are on synthetic chimes from the same generator family the CNN was trained
  on. Real recordings will be harder for it.
- **Reasonable production setup:** rules as the verdict authority plus the CNN as a
  second opinion, with an open-set or spec-distance check (e.g. measured pitch vs.
  catalogue) in front of any learned label.

### 3. Realistic camera capture and display rectification

Up to here the bench analysed the rendered display directly. A real bench films it.
`data_gen/camera.py` now adds, in physical order:

1. perspective placement (camera not frontal, display not filling the image),
2. moiré between the display and sensor grids,
3. a glare spot from the cover glass,
4. Gaussian and motion blur,
5. auto-exposure gain with frame-to-frame flicker,
6. sensor noise.

There are four severity levels (0 = ideal … 3 = severe). The display now carries four
ArUco fiducials in its corners. `visual/rectify.py` detects them, fits a RANSAC
homography over all 16 corners, averages the first 10 good estimates (the camera is
rigid) and warps every frame back into display coordinates before symbol matching and
OCR.

Rectification alone was not enough: the old OCR localisation (bright pixels > 100) took
glare and moiré for text. The message line is now found with a white top-hat transform
(keeps thin strokes, removes smooth glare), horizontal dilation and the largest
connected component.

![Camera views per severity, raw and rectified](docs/images/camera_views.jpg)

`python -m hmi_testbench bench camera`: 12 scenarios per severity (all four warnings),
each analysed on the raw camera image and after rectification:

| Severity | Symbol event correct (raw / rectified) | OCR exact message (raw / rectified) | Requirement text check passes (raw / rectified) |
|---|---|---|---|
| 0 ideal | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % |
| 1 mild | 100 % / 100 % | 33 % / **100 %** | 100 % / 100 % |
| 2 moderate | 100 % / 100 % | 0 % / **58 %** | 50 % / **100 %** |
| 3 severe | 75 % / 75 % | 0 % / 0 % | 8 % / 8 % |

![Message accuracy vs camera severity](docs/images/camera_severity.png)

What the numbers say:

- **Symbols barely need rectification at these levels.** Multi-scale template matching
  inside a generous ROI absorbs the perspective shift. Per-frame symbol accuracy is
  100 % up to severity 2 in both modes.
- **OCR needs it.** Without rectification the fixed message ROI clips the text and
  picks up parts of a fiducial, which OCR reads as stray glyphs. With rectification
  the requirement's text check passes in every scenario up to severity 2. Exact
  character accuracy drops at severity 2 (blur turns "i" into "l"), and the fuzzy
  `text_contains` check absorbs that.
- **Severity 3 is beyond this setup.** 5 px motion blur on 35 px markers defeats ArUco
  detection (in a parameter study, removing only the motion blur restored detection
  of 67 of 80 markers), so no rectification happens. The heavy blur and glare then
  break OCR and a quarter of the symbol detections. A real bench would need a
  shorter exposure, larger fiducials or a vibration-damped mount; the benchmark shows
  where that line is.

## Limitations

- **Still synthetic data.** The camera model (perspective, blur, glare, exposure,
  noise, moiré), the clock model (offset + linear drift) and the acoustic augmentation
  (reverb, speaker EQ, noise) are simple parametric stand-ins. Real benches add
  rolling shutter, PWM backlight flicker, display latency jitter, lens distortion,
  speech and music in the cabin, and non-linear clock wander. Every number here was
  measured against the generator's own ground truth, so it shows that the pipeline and
  verdict logic work and which effects break which stage. It does not predict accuracy
  on a physical bench.
- **Templates come from the same drawing code as the display.** A real bench would use
  reference images from the HMI spec and would have to handle anti-aliasing,
  dimming and colour shifts of the actual panel.
- **ROIs are fixed in display coordinates.** The fiducials handle the camera pose,
  but dynamic layouts or pop-up positions would need a detector stage. Rectification
  assumes a rigid camera (the homography is locked after 10 frames) and fails under
  strong motion blur.
- **OCR without umlauts.** The stock RapidOCR recogniser reads "ü" as "u", so text is
  compared after umlaut folding with a fuzzy threshold. That cannot tell
  "Öl" from "Ol".
- **Chime classifiers.** The rule-based classifier breaks down under reverb and
  in-band noise. The CNN is closed-set (it accepts mistuned tones) and was trained and
  tested on the same synthetic generator family. Overlapping chimes, music and speech
  are not modelled for either.
- **Timing resolution:** symbol/text onsets are quantised to the frame period (40 ms
  at 25 fps). In the synthetic data they switch exactly on frame boundaries, which a
  real display/camera pair does not guarantee. Only the sync flash is timed with
  sub-frame resolution, and that relies on an idealised global-shutter exposure model.
- One warning per scenario. No warning priority or arbitration between
  simultaneous warnings.

## Next steps

- **Trained CNN for symbols**: a small classifier (e.g. MobileNet/ResNet-18
  fine-tuned on bench captures, using the camera model as augmentation) for the
  severity-3 regime where template matching degrades. Keep template matching as a
  cross-check.
- **Chime CNN on real recordings**: fine-tune on recorded cabin audio with
  speech/music/road noise, add an open-set reject option (e.g. spec-distance check
  on the measured pitch, or an "other tone" class) so mistuned tones still FAIL, and
  let the CNN also detect events at SNRs where the DSP detector finds nothing.
- **ECU-TEST integration** via its Python API: wrap `analyze_scenario` as a
  test-step utility so stimuli (CAN/LIN signals) come from the ECU-TEST package and
  the PASS/FAIL checks are written into the ECU-TEST report / test management.
- **Real HiL capture**: a hardware-triggered camera (≥ 60 fps, short exposure) and a
  measurement microphone. Ideally they share a timestamp source; otherwise use
  periodic sync markers so drift can be measured over long recordings. Add a
  real-time mode that evaluates during the stimulus.
- Warning arbitration requirements (priority, sequencing, repetition, mute).
