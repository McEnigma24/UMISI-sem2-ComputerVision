# -*- coding: utf-8 -*-
"""Grafy szkieletu i macierze sąsiedztwa ST-GCN (partycja spatial, K=3)."""

from __future__ import annotations

import numpy as np

# toy7: 0 pelvis, 1 L_sho, 2 L_elb, 3 L_wri, 4 R_sho, 5 R_elb, 6 R_wri
TOY7_EDGES = [(0, 1), (0, 4), (1, 2), (2, 3), (4, 5), (5, 6), (1, 4)]

COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# BlazePose 33 — uproszczony szkielet (połączenia jak w MediaPipe Pose)
MP33_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (0, 9), (0, 10),
]

LAYOUTS = {
    "toy7": (7, TOY7_EDGES, 0),
    "coco17": (17, COCO17_EDGES, 11),
    "mediapipe33": (33, MP33_EDGES, 23),
}


def hop_distance(num_v: int, edges: list[tuple[int, int]], root: int) -> np.ndarray:
    adj = [[] for _ in range(num_v)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    dist = np.full(num_v, 10**9, dtype=np.int32)
    dist[root] = 0
    q = [root]
    for u in q:
        for v in adj[u]:
            if dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def spatial_partition(
    num_v: int, edges: list[tuple[int, int]], root: int
) -> np.ndarray:
    """
    Zwraca A [K=3, V, V]: self, inward (bliżej root), outward.
    Yan et al. ST-GCN, uproszczona implementacja.
    """
    dist = hop_distance(num_v, edges, root)
    a = np.zeros((3, num_v, num_v), dtype=np.float32)
    for i, j in edges:
        if dist[i] == dist[j]:
            a[0, i, j] = 1.0
            a[0, j, i] = 1.0
        elif dist[i] < dist[j]:
            a[1, i, j] = 1.0
            a[2, j, i] = 1.0
        else:
            a[1, j, i] = 1.0
            a[2, i, j] = 1.0
    for v in range(num_v):
        a[0, v, v] = 1.0
    for k in range(3):
        row_sum = a[k].sum(axis=1, keepdims=True)
        row_sum[row_sum < 1e-6] = 1.0
        a[k] /= row_sum
    return a


def get_adjacency(layout: str) -> tuple[np.ndarray, int]:
    if layout not in LAYOUTS:
        raise KeyError(layout)
    num_v, edges, root = LAYOUTS[layout]
    return spatial_partition(num_v, edges, root), num_v