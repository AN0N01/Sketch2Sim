## Table 1. Outcome per circuit

| circuit | photos | pipeline ok | lost at detection | lost at tracing | GT-box tracing ok | median ink % |
|---|---|---|---|---|---|---|
| 166* | 8 | 0 | 8 | 0 | 0/8 | 23.57 |
| 167 | 8 | 0 | 3 | 5 | 0/8 | 18.68 |
| 31 | 8 | 0 | 8 | 0 | 2/8 | 2.91 |
| all | 24 | 0 | 19 | 5 | 2/24 | 17.55 |
| clean (excl. *) | 16 | 0 | 11 | 5 | 2/16 | 9.61 |

`*` = inspected during development, left out of the clean row. 'GT-box tracing' uses the dataset's boxes (the tracer's upper bound); 'pipeline' uses the detector.


## Table 2. Detection by class (count-based per photo)

| class | expected | correct | missed | spurious | recall | precision |
|---|---|---|---|---|---|---|
| diode | 8 | 8 | 0 | 1 | 1 | 0.89 |
| gnd | 16 | 15 | 1 | 0 | 0.94 | 1 |
| resistor | 64 | 36 | 28 | 0 | 0.56 | 1 |
| source | 24 | 9 | 15 | 0 | 0.38 | 1 |
| switch | 8 | 4 | 4 | 7 | 0.50 | 0.36 |

Counts are compared per photo, not per box, so this approximates precision and recall; mAP comes from the detector's own evaluation.


## Table 3. Likely confusions (heuristic: a missed part paired with a spurious one in the same photo)

| expected | detected as | count |
|---|---|---|
| resistor | (not detected) | 22 |
| source | (not detected) | 15 |
| resistor | switch | 5 |
| switch | (not detected) | 4 |
| (nothing there) | switch | 2 |
| resistor | diode | 1 |
| gnd | (not detected) | 1 |


## Table 4. Causes of failure (from failure_causes.csv)

| cause | oracle | pipeline | total |
|---|---|---|---|
| tracing: ruled or grid paper merged nets | 17 | 5 | 22 |
| detector: missed part | 0 | 14 | 14 |
| detector: missed part and wrong class | 0 | 3 | 3 |
| detector: extra part | 0 | 1 | 1 |
| detector: missed part, wrong class, extra part | 0 | 1 | 1 |

5 failures are still unlabelled.