# Project 1 — Adaptive Traffic Signal Control Agent

## 1. Project Idea and Problem Definition

**Problem.** Most junctions in Indian cities run on fixed timers (for example, 30 s of green for each road) whatever the traffic is doing. In rush hour one road builds a long queue while the signal gives green to an almost empty road. This wastes time and fuel, adds pollution and holds up ambulances.

**Goal.** Build an AI agent that watches the queues at a 4-way junction (as a CCTV camera with vehicle counting would) and decides every second whether to **keep** the current green or **switch** to the other road. It should cut waiting time, stay fair to both roads and clear the way for ambulances.

**PEAS description**

| | |
|---|---|
| **Performance** | Low average wait, low maximum wait, more vehicles served, short ambulance delay |
| **Environment** | One 4-way junction (N, S, E, W approaches) with two phases: North–South green or East–West green |
| **Actuators** | Signal lights: keep the phase, or switch it (through a 3 s yellow) |
| **Sensors** | Queue length on each approach, how long the current green and red have lasted, ambulance detector |

**Environment properties:** partially observable (the agent does not know future arrivals), stochastic (random arrivals), sequential, dynamic, discrete actions, single agent.

## 2. Methodology — Agent Architecture and Algorithm

**Agent type: hybrid agent.** A layer of reflex rules for safety and priority sits on top of a model-based, utility-based decision layer.

```
 Camera / sensors                      ADAPTIVE SIGNAL AGENT
 queues N,S,E,W  ─────►  1. PERCEIVE
 green/red time          2. UPDATE MODEL   learn arrival rate of each road
 ambulance?                                (moving average = memory)
                         3. REFLEX RULES   (checked first, in order)
                            R1 ambulance waiting on red road  → SWITCH
                            R2 green < 10 s (minimum green)   → KEEP
                            R3 a road red ≥ 90 s (fairness)   → SWITCH
                         4. UTILITY LAYER  (if no rule fired)
                            simulate next 15 s for KEEP and for SWITCH
                            U(a) = −(predicted vehicle-seconds of waiting)
                                   − switch penalty (lost yellow time)
                            choose action with higher utility
                         5. ACT  ─────►  signal lights  ─────►  junction
```

**Decision-making process (every second):**
1. **Perceive** the queue on each approach, which phase is green and for how long, and whether an ambulance is waiting.
2. **Learn:** arrivals = change in queue + vehicles that left. A moving average turns this into an estimated arrival rate for each road, so the agent adapts when the rush moves from North–South to East–West.
3. **Rules first:** an ambulance on a red road forces a switch. A minimum green of 10 s stops the lights flickering. A maximum red of 90 s makes sure no road is starved.
4. **Utility:** for both possible actions the agent simulates the next 15 seconds with its learned rates. Green roads clear at 0.5 vehicles/s, red roads keep growing, and a switch costs 3 s of yellow with nobody moving. It adds up the waiting (vehicle-seconds), adds a switching penalty, and picks the action with the least predicted waiting.

**Why hybrid?** The rules handle rare, critical cases (ambulances, fairness) that must never be traded away. The utility layer handles normal traffic, where the best choice depends on numbers.

## 3. Demonstration (inputs → outputs)

From `python traffic_agent.py`:

| Situation (input) | Output | Reason |
|---|---|---|
| NS green 25 s, queues N 9, S 7, E 2, W 1 | **KEEP** | Utility keep −224 ≥ switch −313 |
| NS green 40 s, queues N 0, S 1, E 8, W 6 | **SWITCH** | Utility switch −218 > keep −224 |
| Ambulance on East (red) approach | **SWITCH** | R1 ambulance priority |
| Green started only 4 s ago | **KEEP** | R2 minimum green |
| East–West red for 92 s | **SWITCH** | R3 fairness |

The program also prints a live trace of the agent's decisions during the simulated hour.

## 4. Evaluation

A one-hour simulation runs with three traffic periods: North–South rush, then balanced traffic, then East–West rush. Five ambulances arrive during the hour. The **same random traffic** is given to the agent and to a conventional fixed 30 s timer.

| Metric | AI agent | Fixed 30 s timer |
|---|---|---|
| Average wait per vehicle | **6.6 s** | 21.6 s |
| Maximum wait | **67 s** | 104 s |
| Average queue at junction | **3.3 vehicles** | 10.7 vehicles |
| Vehicles served | 1774 | 1762 |
| Still waiting at the end | **6** | 18 |
| Average ambulance delay | **2 s** | 13 s |
| Signal switches | 195 | 112 |

- **Average waiting time fell by 69.5%.**
- Ambulances waited 2 s on average instead of 13 s.
- The learned arrival rates followed the change in traffic. In the last 20 minutes it estimated E 0.19 and W 0.24 against true values of 0.22 and 0.20.
- **Trade-off:** the agent switches more often. Each switch costs yellow time, but it pays off because it gives green where the vehicles are.

`traffic_results.png` plots the total queue minute by minute. The fixed timer's queue grows during the East–West rush; the agent's stays low.

**Limitations / future work:** single junction only; in reality, vehicle detection from cameras is noisy; pedestrians are not modelled. Next steps: coordinate neighbouring junctions ("green waves"), add pedestrian phases, and learn the policy with reinforcement learning (Q-learning).

## 5. How to run

```bash
python traffic_agent.py     # Python 3.8+, matplotlib optional (for the chart)
```

## 6. Likely viva questions

- **What type of agent is this?** A hybrid agent: simple reflex rules plus a model-based, utility-based layer. It keeps internal state (the learned arrival rates).
- **Where is the "model"?** It predicts how the queues will change over the next 15 s for each action, using learned arrival rates and the known discharge rate.
- **Why not only rules ("switch if the other queue is longer")?** Such rules ignore the yellow-time cost of switching and how fast each queue is growing. Utility compares the actual predicted waiting.
- **Why is there a minimum green and a maximum red?** Minimum green stops the lights flickering and allows for driver reaction time. Maximum red guarantees fairness.
- **Is the environment deterministic?** No. Arrivals are random, which makes it stochastic. The agent re-decides every second, so its prediction errors get corrected.
- **How would it get queue lengths in reality?** From CCTV with vehicle detection (e.g. YOLO), inductive loops or radar sensors.
