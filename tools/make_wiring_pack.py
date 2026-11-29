#!/usr/bin/env python3
"""Build a small zip that a partner can use to fill in netlists without the dataset or anything else.

  python tools/make_wiring_pack.py --circuits 363 364 367 371 --out wiring_pack.zip
  (defaults: --netlists data/netlists --tools tools)

The zip contains: README.txt, wire.py, dc_solver.py, and for each circuit its JSON, overlay PNG and a
.wires template (components + terminals listed in comments). Needs wire.py in the same folder as this script.
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wire import terms_for

README = """SKETCH2SIM - WIRING TASK
========================
Goal: for each circuit, write down which component terminals are connected, exactly as DRAWN
(even if the drafter made a mistake; we want what the photo shows, not what they meant).

SETUP (one time)
  Python 3 with numpy:   pip install numpy
  Keep everything in this one folder.

FOR EACH CIRCUIT (about a minute or two)
  1. Open overlays/circuit_<id>.png. Red boxes carry the component ids (R1, VB1, LED1 ...).
     Orange boxes are junction ANNOTATIONS: they include plain wire corners, so do NOT read them as
     connections. Trace the wires yourself.
  2. Open circuit_<id>.wires (a template is provided). Write one line per electrical node, listing the
     terminals that are joined:

        # battery -> switch -> resistor -> LED -> back
        n1: VB1.+ SW1.1
        n2: SW1.2 R1.1
        n3: R1.2 LED1.a
        0:  LED1.k VB1.- GND1

     Node "0" is ground. Any other node names are fine (n1, n2, top ...).
  3. Check it:      python wire.py circuit_<id>.json --solve
     It reports typos (unknown id, wrong terminal name, terminal on two nodes, terminals you forgot) and
     then prints voltages and currents. Sanity check: a series LED circuit should give roughly
     (supply - 2 V) / resistance, with the LED ON. A huge current, or a source with no path back,
     usually means a wiring mistake.

TERMINAL NAMES
  voltage.battery, voltage.dc : +  -       (+ is the LONGER plate of a battery)
  diode.light_emitting, diode : a  k       (a = anode, k = cathode = the bar side the triangle points to)
  resistor, lamp, switch      : 1  2       (either way round)
  gnd                         : just the id, e.g. GND1 (no terminal)

RULES FOR AMBIGUOUS DRAWINGS
  - Wires that cross with NO dot are NOT connected. A dot at a crossing means connected.
  - If you cannot tell, write your best guess and add a line starting with  # ?  explaining the doubt.
    Do not guess silently.
  - If a box has the wrong id, a symbol is missing a box, or a box sits on something that is not a
    component, write it in a # ? comment. Do not edit the JSON files.
  - Ignore component values. Leave the JSON alone.
  - Switches: wire them as drawn. The solver treats them as closed by default.

SEND BACK
  Only the .wires files (and any notes). Nothing else is needed.
"""


def find(netlists, cid):
    out = []
    for p in sorted(Path(netlists).glob("circuit_*.json")):
        if p.stem == f"circuit_{cid}" or p.stem.startswith(f"circuit_{cid}_D"):
            out.append(p)
    return out


def template(jp, ref):
    lines = [f"# Circuit {ref.get('circuit_id', '?')}  ({jp.stem}); source photo {ref.get('reference_image', '?')}",
             f"# Overlay: overlays/{jp.stem}.png", "# Components and their terminals:"]
    for c in ref["components"]:
        t = "(write just the id, e.g. %s)" % c["id"] if c["type"] == "gnd" else " ".join(terms_for(c["type"]))
        lines.append(f"#   {c['id']:<6s} {c['type']:<22s} {t}")
    lines += ["# Write one line per node, for example:", "#   n1: VB1.+ R1.1", "#   0:  VB1.- R1.2 GND1", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", nargs="+", required=True)
    ap.add_argument("--netlists", default="data/netlists")
    ap.add_argument("--tools", default=str(Path(__file__).parent))
    ap.add_argument("--out", default="wiring_pack.zip")
    a = ap.parse_args()
    nl, tools, out = Path(a.netlists), Path(a.tools), Path(a.out)
    tmp = out.parent / "_wiring_pack"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "overlays").mkdir(parents=True)
    for f in ("wire.py", "dc_solver.py"):
        shutil.copy2(tools / f, tmp / f)
    (tmp / "README.txt").write_text(README)
    n = 0
    for cid in a.circuits:
        files = find(nl, cid)
        if not files:
            print(f"WARNING: no JSON found for circuit {cid} in {nl}")
            continue
        for jp in files:
            ref = json.loads(jp.read_text())
            shutil.copy2(jp, tmp / jp.name)
            png = nl / "overlays" / f"{jp.stem}.png"
            if png.exists():
                shutil.copy2(png, tmp / "overlays" / png.name)
            else:
                print(f"WARNING: no overlay for {jp.stem}")
            wp = tmp / f"{jp.stem}.wires"
            wp.write_text(template(jp, ref))
            n += 1
            print(f"packed {jp.stem}")
    shutil.make_archive(str(out.with_suffix("")), "zip", root_dir=tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {out} with {n} circuit file(s)")


if __name__ == "__main__":
    main()
