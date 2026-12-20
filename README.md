# Sketch2Sim

**Take a phone photo of a hand-drawn circuit and get the voltage and current on every part.**

Final project for Introduction to Computer Vision (Dr. Feng Liu, Drexel University) by **Vedita Choudhary** and **Maxwell Nguyen** ([AN0N01](https://github.com/AN0N01)). We designed and built every stage together.

📊 **[Results slides (PDF)](docs/Sketch2Sim-results.pdf)**

## Why

To simulate a sketched circuit today, you redraw every part by hand in a tool like LTspice. Each redraw is another chance to misread a connection, and a wrong wire goes unnoticed until the numbers look off. Sketch2Sim reads the photo directly.

**Scope:** DC circuits with batteries, DC sources, resistors, LEDs/diodes, switches and ground.

## How it works


| Stage | What happens | Built with |
|---|---|---|
| 1. Preprocess | Resize to 1600 px; ink = color distance from the local paper color | OpenCV |
| 2. Detect | YOLOv8s, fine-tuned on hand-drawn circuits, finds each component symbol | Ultralytics |
| 3. Trace | Mask out the detected parts; each remaining blob of ink is one net (wire) | OpenCV |
| 4. Solve | Netlist goes into our own modified nodal analysis (MNA) solver | NumPy |
| 5. Show | Streamlit app: fix any part, value or node, then see V and I drawn on the photo | Streamlit |

**Detector.** YOLOv8s at 1024 px input, trained for 60 epochs on the CGHD hand-drawn circuit dataset (DFKI), filtered to our classes: battery, DC source, resistor, LED, diode, lamp, switch and ground.

**Wire tracing.** Ink is measured as distance in Lab color space from a median-blurred estimate of the paper, so faint pencil and pale pens still count. Detected parts are blanked out, and connected components of what's left become nets. Resistor terminals are its two ends; other parts take their two farthest contacts. Tracer settings were frozen on development photos before the held-out test run.

**Solver.** Resistors are stamped as conductances and sources as extra MNA rows; an LED is a 2 V source when on and an open circuit when off. On a test circuit it matches hand calculations exactly (10.0 mA and 4.55 mA branch currents).


## Results

| Test set | Parts detected | Fully correct wiring |
|---|---|---|
| Our own clean sketches (4 circuits) | **25 / 26 (96%)** | 1 / 4 with no edits; **4 / 4 match hand-solved values** after fixing nodes in the app |
| Unseen CGHD photos (3 circuits × 8 photos) | 72 / 120 (60%) | 0 / 24; every part found in 5 / 24, but wiring failed |

Detection recall on the held-out photos: diode 100%, ground 94%, resistor 56%, switch 50%, source 38%.


### Why the unseen photos failed


1. **Grid and ruled paper** is as dark as the pen, so its lines become "wire" and join every terminal into one net (22 photos).
2. **Tracing, not detection, was the bottleneck:** even with the dataset's perfect boxes, those photos failed.
3. **Missed sources:** only 9 of 24 found; one circuit's 5 V rail symbol never.
4. **Handwriting looks like parts:** the word "Battery" was boxed as a switch.
5. **Wrong terminal spot:** one source connects at its middle, but we look at its ends (5 photos).
6. **Dark, tilted, shadowed photos** add false ink and hide faint strokes.

### What we'd do next

- Remove grid lines first, by filtering out straight, evenly spaced lines before tracing.
- Test on messy photos (grid paper, shadows, tilt) from the start, not just clean sketches.
- Train more classes: capacitors, transistors, meters and handwritten text.
- Bring back perspective correction for tilted photos.

## Run it

```bash
pip install ultralytics opencv-python numpy pandas pillow networkx streamlit
streamlit run tools/demo_app.py
```

The CGHD training images are not included in this repository.

## Layout

```
tools/            dataset builder, wire tracer, MNA solver, evaluation, Streamlit demo
models/           trained YOLOv8s weights (best.pt, baseline_v2.pt)
config/           frozen tracer settings for the held-out run
data/netlists/    reference netlists and traced overlays
data/report/      evaluation tables (per circuit, per class, failure causes)
docs/             results slides
```

## Team

- Vedita Choudhary ([@VeditaChoudhary](https://github.com/VeditaChoudhary))
- Maxwell Nguyen ([@AN0N01](https://github.com/AN0N01))
