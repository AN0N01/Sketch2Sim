"""DC circuit solver (modified nodal analysis) for Sketch2Sim. Pure numpy, no SPICE needed.

Parts are dicts: {"name", "kind", "n1", "n2", "value"} with kind
  R  resistor, value = ohms
  V  DC source, value = volts, terminal 1 (n1) is the + terminal
  D  diode / LED, value = forward drop in volts (default 2.0), terminal 1 is the anode. Piecewise model: off, or a Vf source
  S  switch, value = "closed" or "open"
Node 0 is ground. Every node in `ground_nodes` is merged into node 0.

Sign conventions: v = V(n1) - V(n2); i = current flowing from terminal 1 through the part to terminal 2.
For a source that is delivering power i is NEGATIVE (conventional current leaves the + terminal into the circuit,
so it passes through the source from terminal 2 to terminal 1); `delivered` = -i for sources.
"""
import numpy as np

GMIN = 1e-12


def parse_value(s, default=None):
    """'2.2k' -> 2200, '200Ω' -> 200, '0.4 V' -> 0.4, '4.7M' -> 4.7e6, '10u' -> 1e-5. Returns default if it cannot be read."""
    if s is None:
        return default
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    t = str(s).strip()
    for junk in ("Ω", "ohms", "ohm", "Ohm", "OHM", "V", "v", "A", "a", " ", ","):
        t = t.replace(junk, "")
    mult = {"k": 1e3, "K": 1e3, "M": 1e6, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9}
    try:
        if t and t[-1] in mult:
            return float(t[:-1]) * mult[t[-1]]
        return float(t)
    except ValueError:
        return default


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def solve(parts, ground_nodes=(), max_iter=40):
    warnings = []
    ground = set(ground_nodes) | {0}
    G = lambda n: 0 if n in ground else n

    P = []
    for p in parts:
        q = dict(p)
        q["n1"], q["n2"] = G(p["n1"]), G(p["n2"])
        P.append(q)

    # every connected group of nodes needs a reference: ground if it has one, else the - side of a source, else its lowest node
    uf = _UF()
    for q in P:
        uf.union(q["n1"], q["n2"])
    nodes = sorted({q["n1"] for q in P} | {q["n2"] for q in P} | {0})
    groups = {}
    for n in nodes:
        groups.setdefault(uf.find(n), []).append(n)
    remap = {}
    for r, ns in groups.items():
        if 0 in ns:
            continue
        ref = next((q["n2"] for q in P if q["kind"] == "V" and uf.find(q["n2"]) == r), min(ns))
        remap[ref] = 0
        warnings.append(f"Nodes {sorted(ns)} are not connected to a ground symbol; node {ref} was used as their 0 V reference.")
    for q in P:
        q["n1"], q["n2"] = remap.get(q["n1"], q["n1"]), remap.get(q["n2"], q["n2"])
    if not any(q["kind"] == "V" for q in P):
        warnings.append("There is no voltage source, so every voltage and current is zero.")

    nodes = sorted({q["n1"] for q in P} | {q["n2"] for q in P} | {0})
    idx = {n: i - 1 for i, n in enumerate(nodes) if n != 0}          # unknown index of each non-ground node
    nn = len(idx)

    degree = {}
    for q in P:
        for n in (q["n1"], q["n2"]):
            degree[n] = degree.get(n, 0) + 1
    for n, d in degree.items():
        if d == 1 and n != 0:
            warnings.append(f"Node {n} has only one part attached (a dangling terminal), so no current flows through that part.")

    for q in P:
        if q["kind"] == "R" and not (q["value"] and q["value"] > 0):
            raise ValueError(f"{q['name']}: resistance must be a positive number (got {q['value']!r}).")

    state = {k: True for k, q in enumerate(P) if q["kind"] == "D"}   # diode conducting?
    for it in range(max_iter):
        vsrc = []                                                    # (part index, EMF)
        for k, q in enumerate(P):
            if q["kind"] == "V":
                vsrc.append((k, float(q["value"] or 0.0)))
            elif q["kind"] == "S" and str(q["value"]).strip().lower().startswith("c"):
                vsrc.append((k, 0.0))
            elif q["kind"] == "D" and state[k]:
                vsrc.append((k, float(q["value"] if q["value"] is not None else 2.0)))
        m = len(vsrc)
        A = np.zeros((nn + m, nn + m)); z = np.zeros(nn + m)
        for i in range(nn):
            A[i, i] += GMIN
        for k, q in enumerate(P):
            if q["kind"] == "R":
                g = 1.0 / q["value"]
                a, b = idx.get(q["n1"]), idx.get(q["n2"])
                if a is not None: A[a, a] += g
                if b is not None: A[b, b] += g
                if a is not None and b is not None: A[a, b] -= g; A[b, a] -= g
        slot = {}
        for j, (k, e) in enumerate(vsrc):
            q = P[k]; slot[k] = nn + j
            a, b = idx.get(q["n1"]), idx.get(q["n2"])
            if a is not None: A[a, nn + j] += 1; A[nn + j, a] += 1
            if b is not None: A[b, nn + j] -= 1; A[nn + j, b] -= 1
            z[nn + j] = e
        try:
            x = np.linalg.solve(A, z)
        except np.linalg.LinAlgError:
            raise ValueError("The circuit equations have no unique solution (for example two ideal sources forced across the same nodes).")
        volt = lambda n: 0.0 if n == 0 else x[idx[n]]
        changed = False
        for k, q in enumerate(P):
            if q["kind"] != "D":
                continue
            vd = volt(q["n1"]) - volt(q["n2"])
            vf = float(q["value"] if q["value"] is not None else 2.0)
            if state[k] and x[slot[k]] < -1e-9:
                state[k] = False; changed = True
            elif (not state[k]) and vd > vf + 1e-9:
                state[k] = True; changed = True
        if not changed:
            break
    else:
        warnings.append("The diode/LED on-off state did not settle; the result may be inaccurate.")

    out = []
    for k, q in enumerate(P):
        v = volt(q["n1"]) - volt(q["n2"])
        if q["kind"] == "R":
            i = v / q["value"]
        elif k in slot:
            i = float(x[slot[k]])
        else:
            i = 0.0                                                  # open switch, off diode
        r = {"name": q["name"], "kind": q["kind"], "v": float(v), "i": float(i), "p": float(v * i)}
        if q["kind"] == "V":
            r["delivered"] = -r["i"]
        if q["kind"] == "D":
            r["state"] = "on" if state[k] else "off"
        out.append(r)
    # voltages keyed by the node numbers the caller used (ground nodes and re-referenced nodes read 0 V)
    given = {p["n1"] for p in parts} | {p["n2"] for p in parts} | set(ground_nodes) | {0}
    node_v = {}
    for n in given:
        g = 0 if n in ground else n
        node_v[n] = float(volt(remap.get(g, g)))
    return {"parts": out, "node_v": node_v, "warnings": warnings, "remap": remap}
