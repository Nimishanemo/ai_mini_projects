"""
Project 1: Adaptive Traffic Signal Control Agent
================================================
Real-life problem
-----------------
Most Indian city junctions run on FIXED timers (e.g. 30 s green for each road),
whatever the traffic. During rush hour one road builds a long queue while the
signal gives green to an empty road. This wastes time and fuel, adds pollution,
and holds up ambulances.

Solution: an AI agent that watches the queues (e.g. through a CCTV camera with
vehicle counting) and decides every second whether to KEEP the current green or
SWITCH to the other road.

Agent type: HYBRID agent
    Layer 1 - Simple reflex rules (safety / priority, checked first)
        R1  ambulance waiting on a red road        -> switch now
        R2  green shorter than MIN_GREEN (10 s)     -> keep (no flicker)
        R3  a road has been red > MAX_RED (90 s)    -> switch (fairness)
    Layer 2 - Model-based, utility-based decision
        * the agent LEARNS the arrival rate of each road from what it has seen
          (moving average = internal state / memory)
        * it SIMULATES the next 15 s for both actions (keep, switch)
        * utility = -(total vehicle-seconds of waiting predicted) - switch penalty
        * it picks the action with the higher utility

PEAS
    Performance : low average waiting time, low maximum waiting time,
                  more vehicles served, quick passage for ambulances
    Environment : one 4-way junction (N, S, E, W approaches), two phases
                  (North-South green / East-West green)
    Actuators   : signal lights (keep phase / switch phase via 3 s yellow)
    Sensors     : queue length per approach, waiting time, ambulance detector

Run:  python traffic_agent.py          (standard library only; matplotlib optional)
"""

import random
from collections import deque

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
SIM_SECONDS = 3600          # simulate one hour
DISCHARGE_RATE = 0.5        # vehicles per second per approach while green
YELLOW = 3                  # seconds of yellow when switching (nobody moves)
MIN_GREEN = 10
MAX_RED = 90
HORIZON = 15                # look-ahead of the agent, seconds
SWITCH_PENALTY = 12.0       # extra cost of a switch (lost start-up time)
PHASES = {"NS": ("N", "S"), "EW": ("E", "W")}
OTHER = {"NS": "EW", "EW": "NS"}


def arrival_rates(t):
    """True traffic pattern (unknown to the agent): rush hour shifts over the hour."""
    if t < 1200:      # 0-20 min: morning rush towards city on North-South road
        return {"N": 0.22, "S": 0.18, "E": 0.06, "W": 0.05}
    if t < 2400:      # 20-40 min: balanced
        return {"N": 0.12, "S": 0.11, "E": 0.12, "W": 0.10}
    return {"N": 0.06, "S": 0.05, "E": 0.22, "W": 0.20}   # 40-60 min: East-West rush


# --------------------------------------------------------------------------
# Environment: the junction
# --------------------------------------------------------------------------
class Junction:
    def __init__(self, seed=42):
        self.rng = random.Random(seed)
        self.queues = {d: deque() for d in "NSEW"}   # each item: (arrival_t, is_ambulance)
        self.phase = "NS"
        self.green_since = 0
        self.yellow_left = 0
        self.red_since = {"NS": None, "EW": 0}
        self.credit = {d: 0.0 for d in "NSEW"}
        self.waits = []
        self.ambulance_delays = []
        self.switches = 0
        self.queue_log = []
        # ambulances arrive at fixed, random-looking times on random approaches
        self.ambulance_times = {t: self.rng.choice("NSEW") for t in (400, 1100, 1750, 2600, 3300)}

    def percept(self, t):
        """What the camera / sensors report to the agent."""
        return {
            "t": t,
            "phase": self.phase,
            "in_yellow": self.yellow_left > 0,
            "green_for": t - self.green_since,
            "queues": {d: len(q) for d, q in self.queues.items()},
            "red_for": t - self.red_since[OTHER[self.phase]],
            "ambulance": [d for d, q in self.queues.items() if any(a for _, a in q)],
        }

    def step(self, t, action):
        # 1. arrivals
        for d, rate in arrival_rates(t).items():
            if self.rng.random() < rate:
                self.queues[d].append((t, False))
        if t in self.ambulance_times:
            self.queues[self.ambulance_times[t]].append((t, True))

        # 2. apply action
        if action == "SWITCH" and self.yellow_left == 0:
            self.yellow_left = YELLOW
            self.switches += 1
        if self.yellow_left > 0:
            self.yellow_left -= 1
            if self.yellow_left == 0:            # yellow over -> other road green
                self.red_since[self.phase] = t
                self.phase = OTHER[self.phase]
                self.green_since = t
        else:
            # 3. discharge vehicles on the green approaches
            for d in PHASES[self.phase]:
                self.credit[d] += DISCHARGE_RATE
                # ambulances get priority: other vehicles pull aside
                q = self.queues[d]
                amb = [i for i, (_, a) in enumerate(q) if a]
                if amb:
                    arr, _ = q[amb[0]]
                    del q[amb[0]]
                    self.ambulance_delays.append(t - arr)
                while self.credit[d] >= 1 and q:
                    arr, _ = q.popleft()
                    self.waits.append(t - arr)
                    self.credit[d] -= 1
                if not q:
                    self.credit[d] = min(self.credit[d], 1.0)
        self.queue_log.append(sum(len(q) for q in self.queues.values()))


# --------------------------------------------------------------------------
# The AI agent
# --------------------------------------------------------------------------
class AdaptiveSignalAgent:
    def __init__(self):
        self.prev_queues = None
        self.est_rate = {d: 0.1 for d in "NSEW"}   # learned arrival rates
        self.log = []

    def update_model(self, p):
        """Learn arrival rates: arrivals = change in queue + vehicles discharged."""
        q = p["queues"]
        if self.prev_queues is not None:
            green = PHASES[p["phase"]] if not p["in_yellow"] else ()
            for d in "NSEW":
                served = DISCHARGE_RATE if d in green and self.prev_queues[d] > 0 else 0
                arrivals = max(0.0, q[d] - self.prev_queues[d] + served)
                self.est_rate[d] = 0.98 * self.est_rate[d] + 0.02 * arrivals
        self.prev_queues = dict(q)

    def predict_cost(self, queues, phase, switch):
        """Simulate HORIZON seconds; return predicted vehicle-seconds of waiting."""
        q = {d: float(n) for d, n in queues.items()}
        cost = 0.0
        for s in range(HORIZON):
            green = ()
            if switch:
                if s >= YELLOW:
                    green = PHASES[OTHER[phase]]
            else:
                green = PHASES[phase]
            for d in "NSEW":
                q[d] += self.est_rate[d]
                if d in green:
                    q[d] = max(0.0, q[d] - DISCHARGE_RATE)
                cost += q[d]
        return cost + (SWITCH_PENALTY if switch else 0.0)

    def decide(self, p):
        if p["in_yellow"]:
            return "KEEP", "yellow in progress"
        red_road = OTHER[p["phase"]]
        # Layer 1: reflex rules
        if any(d in PHASES[red_road] for d in p["ambulance"]):
            return "SWITCH", "R1 ambulance waiting on red road"
        if p["green_for"] < MIN_GREEN:
            return "KEEP", "R2 minimum green"
        if p["red_for"] >= MAX_RED and sum(p["queues"][d] for d in PHASES[red_road]) > 0:
            return "SWITCH", "R3 max red time reached (fairness)"
        # Layer 2: utility comparison
        u_keep = -self.predict_cost(p["queues"], p["phase"], switch=False)
        u_switch = -self.predict_cost(p["queues"], p["phase"], switch=True)
        if u_switch > u_keep:
            return "SWITCH", f"utility switch {u_switch:.0f} > keep {u_keep:.0f}"
        return "KEEP", f"utility keep {u_keep:.0f} >= switch {u_switch:.0f}"

    def act(self, p):
        self.update_model(p)
        action, reason = self.decide(p)
        self.log.append((p, action, reason))
        return action


class FixedTimer:
    """Baseline: 30 s green for each road, like a conventional signal."""
    GREEN = 30

    def act(self, p):
        if not p["in_yellow"] and p["green_for"] >= self.GREEN:
            return "SWITCH"
        return "KEEP"


# --------------------------------------------------------------------------
# Running, demonstration and evaluation
# --------------------------------------------------------------------------
def simulate(controller):
    j = Junction(seed=42)
    for t in range(SIM_SECONDS):
        j.step(t, controller.act(j.percept(t)))
    return j


def summary(j):
    w = j.waits
    left = sum(len(q) for q in j.queues.values())
    return {
        "Vehicles served": len(w),
        "Vehicles still waiting at end": left,
        "Average wait (s)": sum(w) / len(w),
        "Maximum wait (s)": max(w),
        "Average queue (vehicles)": sum(j.queue_log) / len(j.queue_log),
        "Signal switches": j.switches,
        "Avg ambulance delay (s)": sum(j.ambulance_delays) / max(1, len(j.ambulance_delays)),
    }


def decision_demo():
    print("=" * 78)
    print(" DECISION-MAKING DEMO: what the agent does in specific situations")
    print("=" * 78)
    agent = AdaptiveSignalAgent()
    agent.prev_queues = None
    agent.est_rate = {"N": 0.2, "S": 0.18, "E": 0.06, "W": 0.05}
    cases = [
        ("NS green, NS queues long, EW nearly empty",
         {"t": 0, "phase": "NS", "in_yellow": False, "green_for": 25,
          "queues": {"N": 9, "S": 7, "E": 2, "W": 1}, "red_for": 25, "ambulance": []}),
        ("NS green but NS empty, EW queue building",
         {"t": 0, "phase": "NS", "in_yellow": False, "green_for": 40,
          "queues": {"N": 0, "S": 1, "E": 8, "W": 6}, "red_for": 40, "ambulance": []}),
        ("Ambulance detected on East approach (red)",
         {"t": 0, "phase": "NS", "in_yellow": False, "green_for": 12,
          "queues": {"N": 10, "S": 9, "E": 1, "W": 0}, "red_for": 12, "ambulance": ["E"]}),
        ("Green just started 4 s ago",
         {"t": 0, "phase": "EW", "in_yellow": False, "green_for": 4,
          "queues": {"N": 12, "S": 10, "E": 0, "W": 0}, "red_for": 4, "ambulance": []}),
        ("East-West red for 92 s (heavy NS traffic)",
         {"t": 0, "phase": "NS", "in_yellow": False, "green_for": 92,
          "queues": {"N": 11, "S": 9, "E": 3, "W": 2}, "red_for": 92, "ambulance": []}),
    ]
    for title, p in cases:
        action, reason = agent.decide(p)
        q = p["queues"]
        print(f"\nSituation: {title}")
        print(f"  Input : phase={p['phase']} green_for={p['green_for']}s  "
              f"queues N={q['N']} S={q['S']} E={q['E']} W={q['W']}  ambulance={p['ambulance']}")
        print(f"  Output: {action:<6}  because {reason}")


def trace_demo(agent):
    print("\n" + "=" * 78)
    print(" LIVE TRACE: first decisions of the hour (morning rush on North-South)")
    print("=" * 78)
    print(f"{'t(s)':>5} {'Phase':>6} {'N':>3} {'S':>3} {'E':>3} {'W':>3}  {'Action':<7} Reason")
    shown = 0
    last = None
    for p, action, reason in agent.log:
        key = (action, reason.split()[0])
        if action == "SWITCH" or key != last or p["t"] % 60 == 0:
            q = p["queues"]
            print(f"{p['t']:>5} {p['phase']:>6} {q['N']:>3} {q['S']:>3} {q['E']:>3} {q['W']:>3}  "
                  f"{action:<7} {reason}")
            shown += 1
        last = key
        if shown >= 25:
            break


def main():
    decision_demo()

    agent = AdaptiveSignalAgent()
    j_agent = simulate(agent)
    j_fixed = simulate(FixedTimer())
    trace_demo(agent)

    print("\n" + "=" * 78)
    print(" EVALUATION: 1 hour, same traffic, AI agent vs fixed 30 s timer")
    print("=" * 78)
    a, f = summary(j_agent), summary(j_fixed)
    print(f"{'Metric':<32}{'AI agent':>12}{'Fixed timer':>14}")
    for k in a:
        print(f"{k:<32}{a[k]:>12.1f}{f[k]:>14.1f}")
    red = 100 * (f["Average wait (s)"] - a["Average wait (s)"]) / f["Average wait (s)"]
    print(f"\nAverage waiting time reduced by {red:.1f}%")
    print(f"Learned arrival rates (true in last 20 min: N .06 S .05 E .22 W .20): "
          + "  ".join(f"{d} {r:.2f}" for d, r in agent.est_rate.items()))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        mins = [t / 60 for t in range(SIM_SECONDS)]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(mins, j_fixed.queue_log, color="#e65100", lw=1.2, label="Fixed 30 s timer")
        ax.plot(mins, j_agent.queue_log, color="#1565c0", lw=1.2, label="AI agent")
        for x in (20, 40):
            ax.axvline(x, color="#999", ls=":")
        ax.text(3, ax.get_ylim()[1] * 0.92, "N-S rush", color="#555")
        ax.text(25, ax.get_ylim()[1] * 0.92, "balanced", color="#555")
        ax.text(45, ax.get_ylim()[1] * 0.92, "E-W rush", color="#555")
        ax.set_xlabel("Minute"); ax.set_ylabel("Vehicles waiting at junction")
        ax.set_title("Total queue at the junction: AI agent vs fixed timer")
        ax.legend(loc="upper right", bbox_to_anchor=(1, 0.85)); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig("traffic_results.png", dpi=130)
        print("Chart saved: traffic_results.png")
    except ImportError:
        print("(Install matplotlib to also get a chart.)")


if __name__ == "__main__":
    main()
