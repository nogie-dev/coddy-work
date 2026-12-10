import numpy as np


theta = np.linspace(0, 2 * np.pi, num=100)

print(f"theta shape={theta.shape} ndim={theta.ndim} dtype={theta.dtype}")

grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(3))
print(f"grid_x shape={grid_x.shape} ndim={grid_x.ndim} dtype={grid_x.dtype}")
print(f"grid_y shape={grid_y.shape} ndim={grid_y.ndim} dtype={grid_y.dtype}")

rng = np.random.default_rng(42)
table = rng.integers(0, 10, size=(4, 3))
print(f"table shape={table.shape} ndim={table.ndim} dtype={table.dtype}")

cross_pattern = np.array([
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0],
])
print(
    f"cross_pattern shape={cross_pattern.shape} "
    f"ndim={cross_pattern.ndim} dtype={cross_pattern.dtype}"
)
print(table)
#print(table.reshape(2,6))
