# Project 2 — Warehouse Order-Picking Robot using A* Search

## 1. Project Idea and Problem Definition

**Problem.** In e-commerce warehouses (Amazon, Flipkart, BigBasket), robots carry items between shelves and the packing dock, thousands of times an hour. The floor is not uniform: shelves block movement, some aisles are congested with workers or other robots, and some areas are wet or ramped. The robot needs the **cheapest (fastest) path**, not just the one with the fewest steps. For an order with several items, it must also choose the **best order** in which to visit the shelves.

**Solution.** Represent the warehouse as a grid and use **A\* search** to find the cheapest path. A\* path costs are then used to choose the best picking sequence for a multi-item order.

## 2. Problem Representation

| Element | Definition |
|---|---|
| **State** | Robot's cell (row, col) on a 14 × 20 grid |
| **Initial state** | Packing dock `D` at (13, 0) |
| **Goal state** | Pick cell next to the item's shelf (7 items, A–G) |
| **Actions** | Move Up, Down, Left or Right into a free cell |
| **Step cost** | Cost of the cell entered: `.` normal floor = 1, `c` congested aisle / loading zone = 3, `w` wet floor / ramp = 5, `#` shelf = blocked |
| **Heuristic h(n)** | Manhattan distance to the goal × 1 (the cheapest cell cost) |
| **Evaluation** | f(n) = g(n) + h(n) |

```
    01234567890123456789
  0 ....................
  1 .##.##.##..##.##.##.
  ...
  5 ...ccccc......wwww..        c = congested (3)   w = wet (5)
  ...
 10 ......cccc..........
 13 D...ccccc...........        D = dock
```

## 3. Cost Calculation

- **g(n)** = sum of the costs of the cells entered from the dock to n.
- **h(n)** = |row − goal_row| + |col − goal_col|. Every move covers at most one row or column and costs at least 1.
  - **Admissible:** h never overestimates the real cost.
  - **Consistent:** h(n) ≤ cost(n, m) + h(m) for every neighbour m.
  - The program checks both properties over the grid (results in Section 6).
- **Tie-breaking:** when two nodes have equal f, the one with the smaller h (closer to the goal) is expanded first. This cuts down needless expansions.

## 4. Algorithm and Search Process

```
OPEN ← {start} ordered by (f, h);  CLOSED ← ∅
loop:
    n ← pop node with lowest f from OPEN
    if n is goal → rebuild path from parent pointers, return
    add n to CLOSED
    for each free neighbour m not in CLOSED:
        g' = g(n) + cost(m)
        if g' < g(m): g(m) = g', parent(m) = n, push m with f = g' + h(m)
```

Implementation: the priority queue is Python's `heapq`. Outdated heap entries are skipped (lazy deletion). The goal test is done when a node is expanded, which guarantees the path is optimal.

**Search trace: Dock → item F (Cooking oil)**, printed by the program:

| Step | Expand | g | h | f | Children added (cell:f) |
|---|---|---|---|---|---|
| 1 | (13, 0) | 0 | 25 | 25 | (12,0):25, (13,1):25 |
| 2 | (12, 0) | 1 | 24 | 25 | (11,0):25 |
| 3 | (11, 0) | 2 | 23 | 25 | (10,0):25 |
| 4 | (10, 0) | 3 | 22 | 25 | (9,0):25, (10,1):25 |
| … | … | … | … | … | … |
| 61 | (7, 19) | 33 | 0 | 33 | **goal reached** |

## 5. Final Solution

**Dock → F: cost 33, 25 moves, 60 nodes expanded.** Directions: Up ×3, Right ×19, Up ×3.

The bottom row from the dock is shorter but passes through the congested loading zone (cost 3 per cell). A\* sends the robot up 3 cells to row 10 instead and crosses only a short congested stretch. The program prints the grid with the path (`*`) and the explored cells (`,`).

**Multi-item order {A, E, F, B}:** the program computes the A\* cost between every pair of stops and tries all 24 visiting orders.

| Picking order | Total cost |
|---|---|
| **Best: Dock → A → B → E → F → Dock** | **86** |
| Worst: Dock → F → A → E → B → Dock | 118 |

Choosing the order well saves **32 s (27%)** per order.

## 6. Evaluation

A\* is compared with Dijkstra (h = 0), Greedy best-first (uses only h) and BFS (fewest steps, ignores floor cost) on 10 routes:

| Route | A\* cost | A\* expanded | Dijkstra cost | Dijkstra expanded | Greedy cost | BFS cost |
|---|---|---|---|---|---|---|
| Dock→A | 16 | 29 | 16 | 48 | 16 | 16 |
| Dock→B | 26 | 53 | 26 | 102 | 30 | 30 |
| Dock→C | 34 | 76 | 34 | 152 | 48 | 56 |
| Dock→D2 | 27 | 56 | 27 | 108 | 31 | 31 |
| Dock→E | 25 | 38 | 25 | 96 | 27 | 25 |
| Dock→F | 33 | 60 | 33 | 148 | 65 | 33 |
| Dock→G | 10 | 10 | 10 | 26 | 10 | 10 |
| A→F | 25 | 52 | 25 | 128 | 47 | 47 |
| G→E | 27 | 76 | 27 | 122 | 29 | 29 |
| C→D2 | 23 | 65 | 23 | 113 | 39 | 39 |

- **Optimality:** A\* found the cheapest path in **10/10** routes. Greedy managed 2/10 and BFS 4/10. Greedy's path to F cost 65, almost double, because it walked straight through the wet floor.
- **Efficiency:** A\* expanded **515** nodes in total against Dijkstra's **1043**, which is **51% fewer**, and it was still always optimal.
- **Heuristic check:** admissible = True, consistent = True.
- `astar_comparison.png` shows A\*, Dijkstra and Greedy side by side, with explored cells shaded.

**Complexity:** O(b^d) in the worst case. On a grid this is O(N log N), where N is the number of cells.

**Limitations / future work:** a single robot on a static map. Next steps: several robots avoiding each other (time-expanded A\* / cooperative A\*), congestion costs that change over time, and diagonal moves.

## 7. How to run

```bash
python warehouse_robot.py         # full demo + evaluation
python warehouse_robot.py A F     # path between any two items (A, B, C, D2, E, F, G)
```
Python 3.8+. matplotlib is optional and draws the comparison picture.

## 8. Likely viva questions

- **Why A\* and not AO\*?** Path finding is an OR problem: at each cell the robot picks one move. AO\* is for AND-OR problems, where a task breaks into sub-tasks that must all be solved.
- **Why Manhattan distance and not Euclidean?** The robot moves only in 4 directions, so Manhattan distance is the tightest admissible estimate. Euclidean is also admissible but weaker, so A\* would expand more nodes.
- **What happens if you multiply h by 3?** It would overestimate (not admissible). A\* would search faster but could return a costlier path, behaving more like Greedy.
- **Why did BFS fail?** BFS minimises the number of moves, not the cost. It happily walks through congested and wet cells.
- **How is the multi-item order solved?** With A\* costs between all pairs of stops, then trying all permutations (a small travelling-salesman problem). For many items you would use a heuristic such as nearest neighbour.
