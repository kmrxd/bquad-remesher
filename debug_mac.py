import math, subprocess, sys
import numpy as np


def grid(around, rows, radius, height):
    V = [(radius(j) * math.cos(2 * math.pi * k / around),
          radius(j) * math.sin(2 * math.pi * k / around), height(j))
         for j in range(rows) for k in range(around)]
    F = []
    for j in range(rows - 1):
        for k in range(around):
            a, b = j * around + k, j * around + (k - 1) % around
            F += [(a, b, b + around), (a, b + around, a + around)]
    for row, z, turn in ((0, height(0) - 0.05, 1), (rows - 1, height(rows - 1) + 0.05, -1)):
        tip = len(V)
        V.append((0, 0, z))
        for k in range(around):
            F.append((row * around + (k - 1) % around, row * around + k, tip)[::turn])
    return np.array(V, float), F


def sphere():
    V, F = grid(500, 300, lambda j: math.sin(math.pi * (j + 1) / 301),
                lambda j: -math.cos(math.pi * (j + 1) / 301))
    axis = np.array((0.5, -0.7, 0.5)); axis /= np.linalg.norm(axis)
    angle = np.arccos(np.clip(V @ axis / np.linalg.norm(V, axis=1), -1, 1))
    V *= np.where(angle < 0.5, 1 - 0.35 * (np.cos(angle / 0.5 * np.pi) + 1) / 2, 1)[:, None]
    V *= (1 + 0.03 * np.sin(9 * V[:, :1]) * np.sin(7 * V[:, 1:2]))
    return V, F


def step():
    profile = [(1.0, 3.0 * i / 300) for i in range(301)]
    profile += [(0.9, 3.0 + 3.0 * i / 300) for i in range(301)]
    return grid(200, 602, lambda j: profile[j][0] + 0.08 * math.sin(1.1 * profile[j][1]),
                lambda j: profile[j][1])


for name, make in (("sphere", sphere), ("step", step)):
    V, F = make()
    with open(name + ".obj", "w") as h:
        for p in V:
            h.write("v %.9g %.9g %.9g\n" % tuple(p))
        for f in F:
            h.write("f %d %d %d\n" % tuple(i + 1 for i in f))
    for attempt in range(2):
        done = subprocess.run([sys.executable, "bquad_remesher/core/run.py", name + ".obj",
                               name + "_out.obj", "1500", "1.0", "3"], capture_output=True, text=True,
                              timeout=900)
        print("RESULT", name, attempt, len(F), "code", done.returncode)
        print(done.stdout[-1500:], done.stderr[-2500:], flush=True)
