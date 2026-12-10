import numpy as np


theta = np.linspace(0, 2 * np.pi, num=100)
print(f"theta shape={theta.shape} ndim={theta.ndim} dtype={theta.dtype}")

grid_x, grid_y = np.meshgrid(np.arange(5), np.arange(3))
print(f"grid_x shape={grid_x.shape} ndim={grid_x.ndim} dtype={grid_x.dtype}")
print(f"grid_y shape={grid_y.shape} ndim={grid_y.ndim} dtype={grid_y.dtype}")

rng = np.random.default_rng(42)
table = rng.integers(0, 10, size=(4, 3))
print(f"table shape={table.shape} ndim={table.ndim} dtype={table.dtype}")
print(table)

cross_pattern = np.array([
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0],
])
cross_filter = np.array([
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0],
])
x_filter = np.array([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1],
])
print(
    f"cross_pattern shape={cross_pattern.shape} "
    f"ndim={cross_pattern.ndim} dtype={cross_pattern.dtype}"
)

reshaped_table = table.reshape(2, 6)
print(f"table.reshape(2, 6)={reshaped_table} shape={reshaped_table.shape}")

flattened_table = table.reshape(-1)
print(f"table.reshape(-1)={flattened_table} shape={flattened_table.shape}")

transposed_table = table.T
print(f"table.T={transposed_table} shape={transposed_table.shape}")

selected_column = table[:, 1]
print(f"table[:, 1]={selected_column} shape={selected_column.shape}")

stepped_slice = table[::2, :2]
print(f"table[::2, :2]={stepped_slice} shape={stepped_slice.shape}")

transposed_column = table[:, 1].T
print(f"table[:, 1].T={transposed_column} shape={transposed_column.shape}")

cross_product = cross_pattern * cross_filter
x_product = cross_pattern * x_filter
score_cross = int(np.sum(cross_product))
score_x = int(np.sum(x_product))
print(f"cross_pattern * cross_filter={cross_product}")
print(f"score_cross={score_cross}")
print(f"cross_pattern * x_filter={x_product}")
print(f"score_x={score_x}")

table_product = table @ np.ones((3, 2), dtype=int)
print(f"table @ np.ones((3, 2))={table_product}")
print(f"table @ np.ones((3, 2)) shape={table_product.shape}")

incompatible_product = table @ np.ones((4, 2), dtype=int)
print(f"table @ np.ones((4, 2))={incompatible_product}")
print(f"table @ np.ones((4, 2)) shape={incompatible_product.shape}")
