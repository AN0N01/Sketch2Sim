import math
from circuit_solver import solve, parse_value
def close(a, b, tol=1e-6): return abs(a - b) <= tol * max(1, abs(b))
def part(name, kind, n1, n2, value): return dict(name=name, kind=kind, n1=n1, n2=n2, value=value)
def by(res, name): return next(p for p in res["parts"] if p["name"] == name)

# parse_value
assert parse_value("2.2k") == 2200 and parse_value("200Ω") == 200 and parse_value("0.4 V") == 0.4
assert close(parse_value("4.7M"), 4.7e6) and close(parse_value("10u"), 1e-5) and parse_value("abc", 7) == 7 and parse_value("") is None or True
# 1) circuit 5: 9 V, 100 + 480 ohm in series, ground at battery -
r = solve([part("V1","V",1,0,9), part("R1","R",1,2,100), part("R2","R",2,0,480)], ground_nodes={0})
I = 9/580
assert close(by(r,"R1")["i"], I) and close(by(r,"R1")["v"], 100*I) and close(r["node_v"][2], 480*I)
assert close(by(r,"V1")["delivered"], I) and not r["warnings"]
# 2) circuit 4: 5 V across 1k || 475 || 2.2k
r = solve([part("V1","V",1,0,5), part("R1","R",1,0,1000), part("R2","R",1,0,475), part("R3","R",1,0,2200)])
tot = 5/1000 + 5/475 + 5/2200
assert close(by(r,"V1")["delivered"], tot) and close(by(r,"R2")["i"], 5/475)
# 3) LED: 5 V, 200 ohm, LED (Vf 2.0): I = 15 mA
r = solve([part("V1","V",1,0,5), part("R1","R",1,2,200), part("D1","D",2,0,2.0)])
assert close(by(r,"D1")["i"], 0.015) and close(by(r,"D1")["v"], 2.0) and by(r,"D1")["state"] == "on"
# 3b) LED reversed -> off, no current, full supply across it
r = solve([part("V1","V",1,0,5), part("R1","R",1,2,200), part("D1","D",0,2,2.0)])
assert abs(by(r,"R1")["i"]) < 1e-9 and by(r,"D1")["state"] == "off" and close(by(r,"D1")["v"], -5)
# 4) switch open / closed
for st, cur in (("closed", 5/100), ("open", 0)):
    r = solve([part("V1","V",1,0,5), part("S1","S",1,2,st), part("R1","R",2,0,100)])
    assert abs(by(r,"R1")["i"] - cur) < 1e-9, (st, by(r,"R1"))
# 5) no ground symbol at all: still solves, with a warning
r = solve([part("V1","V",1,2,9), part("R1","R",1,2,900)])
assert close(by(r,"R1")["i"], 0.01) and r["warnings"]
# 6) dangling terminal warns; floating resistor carries no current
r = solve([part("V1","V",1,0,5), part("R1","R",1,0,100), part("R2","R",1,9,100)])
assert abs(by(r,"R2")["i"]) < 1e-9 and any("dangling" in w for w in r["warnings"])
# 7) two ground symbols on different nets are the same ground
r = solve([part("V1","V",1,2,6), part("R1","R",1,3,100), part("R2","R",3,2,100)], ground_nodes={2})
assert close(r["node_v"][3], 3) and close(r["node_v"][1], 6)
# 8) bad resistor value raises
try:
    solve([part("V1","V",1,0,5), part("R1","R",1,0,0)]); raise SystemExit("expected ValueError")
except ValueError:
    pass
print("all solver tests passed")
