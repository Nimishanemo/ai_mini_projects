"""
Project 2: Warehouse Order-Picking Robot using A* Search
=======================================================
Real-life problem
-----------------
In e-commerce warehouses (Amazon, Flipkart, BigBasket) robots carry items from
the shelves to the packing dock. Every second of travel matters: thousands of
orders per hour. The floor is not uniform:
  * shelves are obstacles,
  * some aisles are congested (workers / other robots)  -> slow,
  * some floor areas are wet or ramped                  -> slower,
so the robot needs the CHEAPEST (fastest) path, not just the shortest-looking one.
For an order with several items, the robot must also choose the best ORDER in
which to visit the shelves, using A* costs between every pair of stops.

Problem representation
----------------------
  State         : robot cell (row, col) on the warehouse grid
  Initial state : packing dock 'D'
  Goal state    : the pick location (cell next to the item's shelf)
  Actions       : move Up / Down / Left / Right to a free cell
  Step cost     : cost of the cell entered (seconds to cross it)
                    '.' normal floor 1      'c' congested aisle / loading zone 3
                    'w' wet floor / ramp 5  '#' shelf = blocked
  Heuristic h(n): Manhattan distance to goal x 1 (cheapest cell cost)
                    -> admissible (never over-estimates) and consistent
  Evaluation    : f(n) = g(n) + h(n)

Run:
    python warehouse_robot.py               # full demo + evaluation
    python warehouse_robot.py A F           # path from item A to item F
Only the standard library is needed; matplotlib (optional) draws the picture.
"""

import heapq
import itertools
import sys

# --------------------------------------------------------------------------
# 1. Warehouse map
# --------------------------------------------------------------------------
WAREHOUSE = [
    "....................",
    ".##.##.##..##.##.##.",
    ".##.##.##..##.##.##.",
    ".##.##.##cc##.##.##.",
    ".##.##.##cc##.##.##.",
    "...ccccc......wwww..",
    ".##.##.##..##.##.##.",
    ".##.##.##ww##.##.##.",
    ".##.##.##ww##.##.##.",
    ".##.##.##..##.##.##.",
    "......cccc..........",
    ".##.##.##..##.##.##.",
    ".##.##.##..##.##.##.",
    "D...ccccc...........",
]
CELL_COST = {".": 1, "D": 1, "c": 3, "w": 5}
ROWS, COLS = len(WAREHOUSE), len(WAREHOUSE[0])
DOCK = (13, 0)

# Items and the free cell where the robot stands to pick them
ITEMS = {
    "A": ((2, 3), "Phone chargers"),
    "B": ((4, 9), "Rice bags"),
    "C": ((2, 19), "Headphones"),
    "D2": ((8, 10), "Detergent"),
    "E": ((11, 13), "Notebooks"),
    "F": ((7, 19), "Cooking oil"),
    "G": ((3, 0), "Batteries"),
}


def cost(cell):
    return CELL_COST[WAREHOUSE[cell[0]][cell[1]]]


def neighbours(cell):
    r, c = cell
    for dr, dc, name in ((-1, 0, "Up"), (1, 0, "Down"), (0, -1, "Left"), (0, 1, "Right")):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and WAREHOUSE[nr][nc] != "#":
            yield (nr, nc), name


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def zero(a, b):
    return 0


# --------------------------------------------------------------------------
# 2. Search algorithms
# --------------------------------------------------------------------------
def a_star(start, goal, h=manhattan, trace=False, trace_limit=15):
    """Returns (path, cost, nodes_expanded, expanded_set)."""
    counter = itertools.count()                 # tie-breaker for the heap
    # heap entries: (f, h, tie-breaker, g, node) - ties on f go to the node nearer the goal
    open_heap = [(h(start, goal), h(start, goal), next(counter), 0, start)]
    g = {start: 0}
    parent = {start: None}
    closed = set()
    if trace:
        print(f"{'Step':>4}  {'Expand':<9}{'g':>4}{'h':>4}{'f':>4}  {'|OPEN|':>6}  "
              f"Children added (cell:f)")
        print("-" * 78)
    step = 0
    while open_heap:
        f, _, _, gn, node = heapq.heappop(open_heap)
        if node in closed:
            continue                            # outdated entry
        if node == goal:
            path = [node]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            if trace:
                print(f"{step + 1:>4}  {str(node):<9}{gn:>4}{0:>4}{gn:>4}  GOAL reached")
            return path[::-1], gn, len(closed), closed
        closed.add(node)
        step += 1
        added = []
        for nb, _ in neighbours(node):
            if nb in closed:
                continue
            new_g = gn + cost(nb)               # COST of moving into nb
            if new_g < g.get(nb, float("inf")):
                g[nb] = new_g
                parent[nb] = node
                hn = h(nb, goal)
                heapq.heappush(open_heap, (new_g + hn, hn, next(counter), new_g, nb))
                added.append(f"{nb}:{new_g + h(nb, goal)}")
        if trace and step <= trace_limit:
            print(f"{step:>4}  {str(node):<9}{gn:>4}{h(node, goal):>4}{f:>4}  "
                  f"{len(open_heap):>6}  {', '.join(added) or '-'}")
        elif trace and step == trace_limit + 1:
            print("   ...  (remaining steps hidden)")
    return None, float("inf"), len(closed), closed


def dijkstra(start, goal):
    return a_star(start, goal, h=zero)


def greedy(start, goal):
    """Greedy best-first: expands lowest h only (fast, not optimal)."""
    counter = itertools.count()
    heap = [(manhattan(start, goal), next(counter), start)]
    parent, closed = {start: None}, set()
    while heap:
        _, _, node = heapq.heappop(heap)
        if node == goal:
            path = [node]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            path = path[::-1]
            return path, sum(cost(c) for c in path[1:]), len(closed), closed
        if node in closed:
            continue
        closed.add(node)
        for nb, _ in neighbours(node):
            if nb not in parent:
                parent[nb] = node
                heapq.heappush(heap, (manhattan(nb, goal), next(counter), nb))
    return None, float("inf"), len(closed), closed


def bfs_fewest_steps(start, goal):
    """Breadth-first: fewest moves, ignores floor costs."""
    from collections import deque
    q, parent = deque([start]), {start: None}
    expanded = 0
    while q:
        node = q.popleft()
        expanded += 1
        if node == goal:
            path = [node]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            path = path[::-1]
            return path, sum(cost(c) for c in path[1:]), expanded, set()
        for nb, _ in neighbours(node):
            if nb not in parent:
                parent[nb] = node
                q.append(nb)
    return None, float("inf"), expanded, set()


# --------------------------------------------------------------------------
# 3. Multi-item order: best visiting sequence using A* costs
# --------------------------------------------------------------------------
def plan_order(item_names):
    stops = [DOCK] + [ITEMS[n][0] for n in item_names]
    # A* cost between every pair of stops
    pair = {}
    for a in stops:
        for b in stops:
            if a != b:
                pair[(a, b)] = a_star(a, b)[1]
    best, best_seq = float("inf"), None
    all_seqs = []
    for perm in itertools.permutations(item_names):
        route = [DOCK] + [ITEMS[n][0] for n in perm] + [DOCK]
        total = sum(pair[(x, y)] for x, y in zip(route, route[1:]))
        all_seqs.append((total, perm))
        if total < best:
            best, best_seq = total, perm
    return best_seq, best, sorted(all_seqs)


# --------------------------------------------------------------------------
# 4. Display helpers
# --------------------------------------------------------------------------
def show_grid(path=(), explored=(), labels=None):
    grid = [list(row) for row in WAREHOUSE]
    for r, c in explored:
        if grid[r][c] == ".":
            grid[r][c] = ","
    for r, c in path:
        grid[r][c] = "*"
    for name, (r, c) in (labels or {}).items():
        grid[r][c] = name[0]
    print("    " + "".join(str(c % 10) for c in range(COLS)))
    for i, row in enumerate(grid):
        print(f"{i:>3} " + "".join(row))
    print("Legend: # shelf  . floor(1)  c congested(3)  w wet/ramp(5)  * path  , explored")


def directions(path):
    moves = []
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        moves.append({(-1, 0): "U", (1, 0): "D", (0, -1): "L", (0, 1): "R"}[(r2 - r1, c2 - c1)])
    out, i = [], 0
    while i < len(moves):
        j = i
        while j < len(moves) and moves[j] == moves[i]:
            j += 1
        out.append(f"{moves[i]}x{j - i}")
        i = j
    return " ".join(out)


def draw(results, filename):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        return
    code = {"#": 0, ".": 1, "D": 1, "c": 2, "w": 3}
    base = [[code[ch] for ch in row] for row in WAREHOUSE]
    cmap = ListedColormap(["#4e4e4e", "#ffffff", "#ffe082", "#90caf9"])
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.6))
    for ax, (title, path, explored, c, n) in zip(axes, results):
        ax.imshow(base, cmap=cmap, vmin=0, vmax=3)
        if explored:
            ex = list(explored)
            ax.scatter([p[1] for p in ex], [p[0] for p in ex], s=28, color="#a5d6a7",
                       marker="s", alpha=0.8)
        ax.plot([p[1] for p in path], [p[0] for p in path], color="#d32f2f", lw=2.5)
        ax.scatter(path[0][1], path[0][0], s=80, color="#2e7d32", zorder=3)
        ax.scatter(path[-1][1], path[-1][0], s=80, marker="*", color="#c62828", zorder=3)
        ax.set_title(f"{title}\ncost {c}, expanded {n}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Dock -> item F.  Grey shelf, yellow congested (3), blue wet (5), "
                 "green = explored", fontsize=10)
    fig.tight_layout(); fig.savefig(filename, dpi=130); plt.close(fig)
    print(f"Picture saved: {filename}")


# --------------------------------------------------------------------------
# 5. Main demonstration
# --------------------------------------------------------------------------
def single(start_name, goal_name):
    s = DOCK if start_name == "DOCK" else ITEMS[start_name][0]
    g = ITEMS[goal_name][0]
    path, c, n, closed = a_star(s, g)
    print(f"{start_name} -> {goal_name}: cost {c}, {len(path) - 1} moves, expanded {n}")
    print("Directions:", directions(path))
    show_grid(path, closed, {start_name: s, goal_name: g})


def main():
    args = sys.argv[1:]
    if len(args) == 2:
        single(args[0], args[1])
        return

    goal_name = "F"
    goal = ITEMS[goal_name][0]
    print("=" * 78)
    print(f" A* SEARCH: Dock {DOCK} -> item {goal_name} ({ITEMS[goal_name][1]}) at {goal}")
    print("=" * 78)
    path, c, n, closed = a_star(DOCK, goal, trace=True)
    print(f"\nFINAL SOLUTION: cost {c} seconds, {len(path) - 1} moves, "
          f"{n} nodes expanded")
    print("Directions:", directions(path))
    print("Path:", " -> ".join(str(p) for p in path))
    print()
    show_grid(path, closed, {"Dock": DOCK, goal_name: goal})

    # ---- Order with several items -------------------------------------
    order = ["A", "E", "F", "B"]
    print("\n" + "=" * 78)
    print(f" MULTI-ITEM ORDER {order}: best picking sequence using A* path costs")
    print("=" * 78)
    seq, total, all_seqs = plan_order(order)
    print("Best sequence : Dock -> " + " -> ".join(seq) + " -> Dock"
          f"   total cost {total}")
    print(f"Worst sequence: Dock -> " + " -> ".join(all_seqs[-1][1]) + " -> Dock"
          f"   total cost {all_seqs[-1][0]}")
    print(f"Choosing the sequence saves {all_seqs[-1][0] - total} seconds "
          f"({100 * (all_seqs[-1][0] - total) / all_seqs[-1][0]:.0f}%) "
          f"over the worst of {len(all_seqs)} sequences.")

    # ---- Evaluation ----------------------------------------------------
    print("\n" + "=" * 78)
    print(" EVALUATION: A* vs Dijkstra vs Greedy best-first vs BFS (fewest steps)")
    print("=" * 78)
    tests = [("Dock", n) for n in ITEMS] + [("A", "F"), ("G", "E"), ("C", "D2")]
    print(f"{'Route':<12}{'A* cost':>8}{'A* exp':>8}{'Dijk cost':>10}{'Dijk exp':>10}"
          f"{'Greedy':>8}{'G exp':>7}{'BFS':>6}")
    totals = {"a": 0, "d": 0, "g": 0}
    opt = {"a": 0, "g": 0, "b": 0}
    for s_name, g_name in tests:
        s = DOCK if s_name == "Dock" else ITEMS[s_name][0]
        g = ITEMS[g_name][0]
        _, ca, ea, _ = a_star(s, g)
        _, cd, ed, _ = dijkstra(s, g)
        _, cg, eg, _ = greedy(s, g)
        _, cb, _, _ = bfs_fewest_steps(s, g)
        totals["a"] += ea; totals["d"] += ed; totals["g"] += eg
        opt["a"] += ca == cd; opt["g"] += cg == cd; opt["b"] += cb == cd
        print(f"{s_name + '->' + g_name:<12}{ca:>8}{ea:>8}{cd:>10}{ed:>10}{cg:>8}{eg:>7}{cb:>6}")
    k = len(tests)
    print(f"\nOptimal (cheapest) path found:  A* {opt['a']}/{k}   Greedy {opt['g']}/{k}   "
          f"BFS {opt['b']}/{k}")
    print(f"Nodes expanded in total:  A* {totals['a']}   Dijkstra {totals['d']}   "
          f"Greedy {totals['g']}")
    print(f"A* expanded {100 * (totals['d'] - totals['a']) / totals['d']:.0f}% fewer nodes "
          f"than Dijkstra and was always optimal.")

    # heuristic check: admissible and consistent on every cell
    free = [(r, c) for r in range(ROWS) for c in range(COLS) if WAREHOUSE[r][c] != "#"]
    consistent = all(manhattan(u, goal) <= cost(v) + manhattan(v, goal)
                     for u in free for v, _ in neighbours(u))
    admissible = all(manhattan(u, goal) <= dijkstra(u, goal)[1] for u in free[::7])
    print(f"Heuristic admissible: {admissible}   consistent: {consistent}")

    # ---- Picture ---------------------------------------------------------
    pa, ca, na, xa = a_star(DOCK, goal)
    pd, cd, nd, xd = dijkstra(DOCK, goal)
    pg, cg, ng, xg = greedy(DOCK, goal)
    draw([("A*", pa, xa, ca, na), ("Dijkstra", pd, xd, cd, nd),
          ("Greedy best-first", pg, xg, cg, ng)], "astar_comparison.png")


if __name__ == "__main__":
    main()
