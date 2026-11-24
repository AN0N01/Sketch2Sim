#!/usr/bin/env python3
"""Fill the "nodes" of a drafted netlist JSON from a short wiring file, then optionally solve it.

  python tools/wire.py data/netlists/circuit_166.json            # reads data/netlists/circuit_166.wires
  python tools/wire.py data/netlists/circuit_166.json --init     # create the .wires template first
  python tools/wire.py data/netlists/circuit_166.json --solve    # also runs the DC solver
  python tools/wire.py data/netlists/circuit_166.json --switch SW1=open --solve

Wiring file: one line per electrical node. "name: terminal terminal ..." = these terminals are connected.
  # comment
  n1: VB1.+ R1.1 SW1.1
  n2: R1.2 LED1.a
  0:  LED1.k VB1.- GND1

Terminal names:  sources (voltage.battery, voltage.dc): + -    (+ is the longer plate of a battery)
                 diode / LED: a k                              (a = anode, k = cathode: the side the triangle points to)
                 resistor, lamp, switch: 1 2                   (either way round)
                 gnd: just the id, no terminal (e.g. GND1)
Node "0" is ground. Use any other names you like (n1, n2, top, mid ...).
"""
import argparse, json, re, sys
from pathlib import Path

TERMS = {"voltage.battery": ["+", "-"], "voltage.dc": ["+", "-"],
         "diode.light_emitting": ["a", "k"], "diode": ["a", "k"]}
DEFAULT_TERMS = ["1", "2"]


def terms_for(ctype):
    return TERMS.get(ctype, DEFAULT_TERMS)


def make_template(jp, ref):
    lines = [f"# Circuit {ref.get('circuit_id', '?')}  ({jp.stem}); source photo {ref.get('reference_image', '?')}",
             f"# Overlay: overlays/{jp.stem}.png  (next to this file)", "# Components and their terminals:"]
    for c in ref["components"]:
        t = f"(write just the id, e.g. {c['id']})" if c["type"] == "gnd" else " ".join(terms_for(c["type"]))
        lines.append(f"#   {c['id']:<6s} {c['type']:<22s} {t}")
    lines += ["# Write one line per node, for example:", "#   n1: VB1.+ R1.1", "#   0:  VB1.- R1.2 GND1", ""]
    return "\n".join(lines)


def parse_wires(text):
    groups = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"line {n}: expected 'node: terminal terminal ...', got {line!r}")
        name, rest = line.split(":", 1)
        groups.append((name.strip(), [t for t in re.split(r"[\s,]+", rest.strip()) if t], n))
    return groups


def apply_wires(ref, groups):
    comps = {c["id"]: c for c in ref["components"]}
    assigned = {}                                    # (id, terminal index) -> node
    for name, toks, n in groups:
        for tok in toks:
            if "." in tok:
                cid, term = tok.split(".", 1)
            else:
                cid, term = tok, None
            if cid not in comps:
                raise ValueError(f"line {n}: unknown component {cid!r}. Known: {', '.join(comps)}")
            c = comps[cid]
            if c["type"] == "gnd":
                key = (cid, 0)
            else:
                names = terms_for(c["type"])
                if term is None or term.lower() not in names:
                    raise ValueError(f"line {n}: {tok!r}: {cid} is a {c['type']}, use {cid}.{names[0]} or {cid}.{names[1]}")
                key = (cid, names.index(term.lower()))
            if key in assigned and assigned[key] != name:
                raise ValueError(f"line {n}: {tok} is already on node {assigned[key]!r}, now also on {name!r}")
            assigned[key] = name
    missing = []
    for cid, c in comps.items():
        need = 1 if c["type"] == "gnd" else 2
        for i in range(need):
            if (cid, i) not in assigned:
                label = cid if c["type"] == "gnd" else f"{cid}.{terms_for(c['type'])[i]}"
                missing.append(label)
    if missing:
        raise ValueError("terminals not wired: " + ", ".join(missing))
    for cid, c in comps.items():
        need = 1 if c["type"] == "gnd" else 2
        c["nodes"] = [assigned[(cid, i)] for i in range(need)]
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--wires", help="wiring file (default: same name with .wires)")
    ap.add_argument("--init", action="store_true", help="create the .wires template if it does not exist, then stop")
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--switch", nargs="*", default=[], help="e.g. SW1=open")
    a = ap.parse_args()
    jp = Path(a.json_path)
    wp = Path(a.wires) if a.wires else jp.with_suffix(".wires")
    ref = json.loads(jp.read_text())
    if a.init:
        if wp.exists():
            sys.exit(f"{wp} already exists, not overwriting it")
        wp.write_text(make_template(jp, ref))
        print(f"created {wp}: open it and add one line per node")
        return
    if not wp.exists():
        names = ", ".join(f"{c['id']}({c['type']})" for c in ref["components"])
        sys.exit(f"no wiring file at {wp}. Create it. Components in this circuit:\n  {names}")
    try:
        ref = apply_wires(ref, parse_wires(wp.read_text()))
    except ValueError as e:
        sys.exit(f"error: {e}")
    jp.write_text(json.dumps(ref, indent=2))
    print(f"filled nodes of {len(ref['components'])} components -> {jp}")
    if a.solve:
        sys.path.insert(0, str(Path(__file__).parent))
        import dc_solver
        try:
            r = dc_solver.solve(ref, dict(s.split("=") for s in a.switch))
        except ValueError as e:
            sys.exit(f"solver error: {e}")
        print("node voltages (V):", {k: round(v, 4) for k, v in sorted(r["node_voltages"].items())})
        for cid, d in r["components"].items():
            print(f"  {cid:>6s} {d['V']:9.4f} V {d['I'] * 1000:10.4f} mA")
        for d, on in r["diode_states"].items():
            print(f"  {d} {'ON' if on else 'OFF'}")


if __name__ == "__main__":
    main()
