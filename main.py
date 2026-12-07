"""
Travelling Salesperson Problem using Branch and Bound (Reduced Cost Matrix)
Run: python main.py
Dependencies: matplotlib, numpy, pillow
"""
import math
import heapq
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

INF = float("inf")
COST = [
    [INF, 20, 30, 10, 11],
    [15, INF, 16, 4, 2],
    [3, 5, INF, 2, 4],
    [19, 6, 18, INF, 3],
    [16, 4, 7, 16, INF],
]
START = 0

def reduce_matrix(matrix):
    """Perform row and column reduction; return matrix and added lower-bound cost."""
    m = [row[:] for row in matrix]
    reduction = 0.0
    for i in range(len(m)):
        finite = [x for x in m[i] if math.isfinite(x)]
        if finite:
            mn = min(finite)
            if mn > 0:
                reduction += mn
                m[i] = [x - mn if math.isfinite(x) else INF for x in m[i]]
    for j in range(len(m)):
        finite = [m[i][j] for i in range(len(m)) if math.isfinite(m[i][j])]
        if finite:
            mn = min(finite)
            if mn > 0:
                reduction += mn
                for i in range(len(m)):
                    if math.isfinite(m[i][j]):
                        m[i][j] -= mn
    return m, reduction

def branch_and_bound_tsp(cost):
    n = len(cost)
    root_matrix, root_reduction = reduce_matrix(cost)
    root_bound = root_reduction
    # Priority queue always expands the live node with the smallest lower bound.
    pq = [(root_bound, 0, START, [START], root_matrix)]
    serial = 1
    best_cost, best_path = INF, None
    expanded = pruned = 0

    while pq:
        bound, _, current, path, matrix = heapq.heappop(pq)
        if bound >= best_cost:
            pruned += 1
            continue
        expanded += 1

        if len(path) == n:
            total = sum(cost[path[k]][path[k+1]] for k in range(n-1))
            total += cost[path[-1]][START]
            if total < best_cost:
                best_cost, best_path = total, path + [START]
            continue

        for nxt in range(n):
            if nxt in path or not math.isfinite(matrix[current][nxt]):
                continue

            child = [row[:] for row in matrix]
            edge_cost_in_reduced_matrix = matrix[current][nxt]

            # The current city cannot be departed from again.
            child[current] = [INF] * n
            # The next city cannot be entered again.
            for row in range(n):
                child[row][nxt] = INF
            # Disallow returning to the start before all cities are visited.
            if len(path) + 1 < n:
                child[nxt][START] = INF

            child, extra_reduction = reduce_matrix(child)
            child_bound = bound + edge_cost_in_reduced_matrix + extra_reduction

            if child_bound < best_cost:
                heapq.heappush(pq, (child_bound, serial, nxt, path + [nxt], child))
                serial += 1
            else:
                pruned += 1

    return best_path, int(best_cost), expanded, pruned, int(root_bound)

def animate_tour(path, cost):
    n = len(COST)
    angles = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, n, endpoint=False)
    pos = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(angles)}
    fig, ax = plt.subplots(figsize=(7, 5.5))

    def frame(k):
        ax.clear()
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.25, 1.2)
        for i in range(n):
            for j in range(n):
                if i != j:
                    x1, y1 = pos[i]; x2, y2 = pos[j]
                    ax.annotate("", xy=(x2*.84, y2*.84), xytext=(x1*.84, y1*.84),
                                arrowprops=dict(arrowstyle="->", color="lightgray", lw=.8))
        upto = min(k+1, len(path))
        for z in range(upto-1):
            i, j = path[z], path[z+1]
            x1, y1 = pos[i]; x2, y2 = pos[j]
            ax.annotate("", xy=(x2*.84, y2*.84), xytext=(x1*.84, y1*.84),
                        arrowprops=dict(arrowstyle="->", color="#D9534F", lw=3))
        for i, (x, y) in pos.items():
            ax.scatter([x], [y], s=800, color="#17365D")
            ax.text(x, y, str(i+1), color="white", ha="center", va="center", weight="bold")
        ax.set_title("TSP — Branch & Bound (Reduced Cost Matrix)", weight="bold")
        label = " → ".join(str(x+1) for x in path[:upto])
        if k >= len(path)-1:
            label += f"    |    Optimal cost = {cost}"
        ax.text(0, -1.12, label, ha="center", fontsize=10)
    animation = FuncAnimation(fig, frame, frames=len(path), interval=900, repeat=True)
    animation.save("tsp_branch_bound_animation.gif", writer=PillowWriter(fps=1.2))
    plt.show()

if __name__ == "__main__":
    route, minimum_cost, expanded, pruned, initial_bound = branch_and_bound_tsp(COST)
    print("=" * 62)
    print("TRAVELLING SALESPERSON PROBLEM — BRANCH & BOUND")
    print("Method: Reduced Cost Matrix")
    print("=" * 62)
    print(f"Initial lower bound : {initial_bound}")
    print("Optimal tour        : " + " -> ".join(str(x+1) for x in route))
    print(f"Minimum tour cost   : {minimum_cost}")
    print(f"Expanded nodes      : {expanded}")
    print(f"Pruned nodes        : {pruned}")
    print("=" * 62)
    animate_tour(route, minimum_cost)
