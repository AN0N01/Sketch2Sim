#!/usr/bin/env python3
"""Minimal DC solver (modified nodal analysis) for Sketch2Sim netlists.

  python tools/dc_solver.py data/netlists/circuit_166.json
  python tools/dc_solver.py data/netlists/circuit_166.json --switch SW1=open
  python tools/dc_solver.py --selftest

Netlist format = the reference JSON used by draft_netlists.py: {"components": [{"id","type","nodes","value"}]}
  voltage.battery / voltage.dc : nodes [positive, negative], value in volts (default 9)
  resistor / lamp              : nodes [a, b], value in ohms (defaults 1000 / 100)
  diode.light_emitting / diode : nodes [anode, cathode], value = forward drop in volts (defaults 2.0 / 0.7)
  switch                       : nodes [a, b], closed unless overridden (--switch ID=open)
  gnd                          : one node, tied to ground. Node "0" is also ground.
Diodes use a constant-forward-drop model (ON = voltage source Vf, OFF = open), iterated until consistent.
"""
import argparse, json, re, sys
import numpy as np

DEFAULTS = {"voltage.battery": 9.0, "voltage.dc": 9.0, "resistor": 1000.0, "lamp": 100.0,
            "diode.light_emitting": 2.0, "diode": 0.7}
SOURCES = {"voltage.battery", "voltage.dc"}
DIODES = {"diode.light_emitting", "diode"}
RESISTIVE = {"resistor", "lamp"}
GMIN = 1e-12


def parse_value(v, default):
    if v is None or str(v).strip() == "":
        return default
    s = re.sub(r"(ohms?|Ω|[Vv])$", "", str(v).strip()).strip()
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*(meg|[pnumkKMG])?", s)
    if not m:
        raise ValueError(f"cannot parse value {v!r}")
    x, u = float(m.group(1)), m.group(2)
    if u == "meg":
        x *= 1e6
    elif u:
        x *= {"p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}[u]
    return x


def solve(netlist, switches=None):
    switches = switches or {}
    comps = netlist["components"]
    names = set()
    for c in comps:
        for n in c["nodes"]:
            if n is None:
                raise ValueError(f"{c['id']} has an unconnected (null) node: fill in the netlist first")
            names.add(str(n))
    ground = {"0"} | {str(n) for c in comps if c["type"] == "gnd" for n in c["nodes"]}
    if not (ground & names):                      # no ground drawn: use the first source's negative terminal
        src = next((c for c in comps if c["type"] in SOURCES), None)
        if src is None:
            raise ValueError("no voltage source in the circuit")
        ground = {str(src["nodes"][1])}
    idx = {n: i for i, n in enumerate(sorted(names - ground))}
    n_nodes = len(idx)

    def ix(name):
        return idx.get(str(name))                 # None = ground

    resistors, sources, switch_list, diodes = [], [], [], []
    for c in comps:
        t, cid, nd = c["type"], c["id"], c["nodes"]
        if t == "gnd":
            continue
        if t in RESISTIVE:
            resistors.append((cid, nd[0], nd[1], max(parse_value(c.get("value"), DEFAULTS[t]), 1e-6)))
        elif t in SOURCES:
            sources.append((cid, nd[0], nd[1], parse_value(c.get("value"), DEFAULTS[t])))
        elif t == "switch":
            switch_list.append((cid, nd[0], nd[1], switches.get(cid, "closed") != "open"))
        elif t in DIODES:
            diodes.append((cid, nd[0], nd[1], parse_value(c.get("value"), DEFAULTS[t])))
        else:
            raise ValueError(f"unsupported component type {t!r} ({cid})")

    state = {d[0]: True for d in diodes}

    def assemble():
        vs = [(cid, p, q, E, "src") for cid, p, q, E in sources]
        vs += [(cid, p, q, 0.0, "sw") for cid, p, q, closed in switch_list if closed]
        vs += [(cid, p, q, Vf, "diode") for cid, p, q, Vf in diodes if state[cid]]
        size = n_nodes + len(vs)
        A, b = np.zeros((size, size)), np.zeros(size)
        for i in range(n_nodes):
            A[i, i] += GMIN
        for _, p, q, R in resistors:
            g, a, k = 1.0 / R, ix(p), ix(q)
            for u, w, s in ((a, a, g), (k, k, g), (a, k, -g), (k, a, -g)):
                if u is not None and w is not None:
                    A[u, w] += s
        for j, (_, p, q, E, _) in enumerate(vs):
            row, a, k = n_nodes + j, ix(p), ix(q)
            if a is not None:
                A[row, a] += 1; A[a, row] += 1
            if k is not None:
                A[row, k] -= 1; A[k, row] -= 1
            b[row] = E
        try:
            x = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            raise ValueError("singular circuit: probably a loop of ideal sources or a source wired across itself")
        return vs, x

    def V(x, name):
        i = ix(name)
        return 0.0 if i is None else x[i]

    for _ in range(50):
        vs, x = assemble()
        pos = {v[0]: j for j, v in enumerate(vs)}
        changed = False
        for cid, p, q, Vf in diodes:
            if state[cid] and x[n_nodes + pos[cid]] < -1e-9:
                state[cid], changed = False, True
            elif not state[cid] and V(x, p) - V(x, q) > Vf + 1e-9:
                state[cid], changed = True, True
        if not changed:
            break

    out = {"node_voltages": {n: float(x[i]) for n, i in idx.items()}, "components": {}, "diode_states": dict(state)}
    for g in ground:
        out["node_voltages"][g] = 0.0
    for cid, p, q, R in resistors:
        v = V(x, p) - V(x, q)
        out["components"][cid] = {"V": float(v), "I": float(v / R)}
    for cid, p, q, E in sources:
        out["components"][cid] = {"V": float(V(x, p) - V(x, q)), "I": float(-x[n_nodes + pos[cid]])}
    for cid, p, q, closed in switch_list:
        out["components"][cid] = {"V": float(V(x, p) - V(x, q)), "I": float(x[n_nodes + pos[cid]]) if closed else 0.0}
    for cid, p, q, Vf in diodes:
        out["components"][cid] = {"V": float(V(x, p) - V(x, q)), "I": float(x[n_nodes + pos[cid]]) if state[cid] else 0.0}
    return out


def _nl(*comps):
    return {"components": [{"id": i, "type": t, "nodes": n, "value": v} for i, t, n, v in comps]}


def selftest():
    def close(a, b, tol=1e-6):
        assert abs(a - b) < tol, f"{a} != {b}"
    r = solve(_nl(("V1", "voltage.battery", ["n1", "0"], "9"), ("R1", "resistor", ["n1", "0"], "1k")))
    close(r["components"]["R1"]["I"], 0.009); close(r["components"]["V1"]["I"], 0.009); close(r["node_voltages"]["n1"], 9)
    r = solve(_nl(("V1", "voltage.dc", ["n1", "0"], "10"), ("R1", "resistor", ["n1", "n2"], "1k"), ("R2", "resistor", ["n2", "0"], "2k")))
    close(r["node_voltages"]["n2"], 20 / 3); close(r["components"]["R1"]["I"], 10 / 3000)
    led = _nl(("V1", "voltage.battery", ["n1", "0"], "9"), ("R1", "resistor", ["n1", "n2"], "330"), ("D1", "diode.light_emitting", ["n2", "0"], None))
    r = solve(led)
    close(r["components"]["D1"]["I"], 7 / 330); close(r["node_voltages"]["n2"], 2.0); assert r["diode_states"]["D1"]
    rev = _nl(("V1", "voltage.battery", ["n1", "0"], "9"), ("R1", "resistor", ["n1", "n2"], "330"), ("D1", "diode.light_emitting", ["0", "n2"], None))
    r = solve(rev)
    close(r["components"]["D1"]["I"], 0.0, 1e-9); close(r["node_voltages"]["n2"], 9.0); assert not r["diode_states"]["D1"]
    sw = _nl(("V1", "voltage.battery", ["n1", "0"], "9"), ("SW1", "switch", ["n1", "n2"], None), ("R1", "resistor", ["n2", "0"], "1k"))
    close(solve(sw)["components"]["R1"]["I"], 0.009)
    r = solve(sw, {"SW1": "open"}); close(r["components"]["R1"]["I"], 0.0, 1e-9); close(r["node_voltages"]["n2"], 0.0, 1e-6)
    r = solve(_nl(("V1", "voltage.battery", ["n1", "0"], "6"), ("R1", "resistor", ["n1", "0"], "1k"), ("R2", "resistor", ["n1", "0"], "1k")))
    close(r["components"]["V1"]["I"], 0.012)
    r = solve(_nl(("V1", "voltage.battery", ["n1", "n9"], "5"), ("G1", "gnd", ["n9"], None), ("R1", "resistor", ["n1", "n9"], "1k")))
    close(r["components"]["R1"]["I"], 0.005)
    r = solve(_nl(("V1", "voltage.battery", ["n1", "0"], "5"), ("V2", "voltage.dc", ["n2", "n1"], "4"), ("R1", "resistor", ["n2", "0"], "1k")))
    close(r["components"]["R1"]["I"], 0.009)
    r = solve(_nl(("V1", "voltage.battery", ["a", "b"], "9"), ("R1", "resistor", ["a", "b"], "1k")))   # no ground drawn
    close(r["components"]["R1"]["I"], 0.009)
    for v, x in (("4.7k", 4700), ("2.2M", 2.2e6), ("330", 330), ("1meg", 1e6), ("10 V", 10), ("100m", 0.1)):
        close(parse_value(v, None), x, 1e-9)
    print("all self-tests passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("netlist", nargs="?")
    ap.add_argument("--switch", nargs="*", default=[], help="e.g. SW1=open")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not a.netlist:
        selftest(); return
    sw = dict(s.split("=") for s in a.switch)
    try:
        r = solve(json.load(open(a.netlist)), sw)
    except ValueError as e:
        sys.exit(f"error: {e}")
    print("node voltages (V):")
    for n, v in sorted(r["node_voltages"].items()):
        print(f"  {n:>8s} {v:10.4f}")
    print("components (V across, I through in mA):")
    for cid, d in r["components"].items():
        print(f"  {cid:>8s} {d['V']:10.4f} V {d['I'] * 1000:10.4f} mA")
    for d, on in r["diode_states"].items():
        print(f"  {d} {'ON' if on else 'OFF'}")


if __name__ == "__main__":
    main()
