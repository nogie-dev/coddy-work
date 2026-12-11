import time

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

# AI 초안: p와 q의 * 및 @ 결과를 출력해 두 연산을 비교한다.
p = np.array([
    [2, 0],
    [1, 3],
])
q = np.array([
    [1, 4],
    [2, 5],
])
print(f"p={p}")
print(f"q={q}")
print(f"p * q={p * q}")
print(f"p @ q={p @ q}")

# AI 초안: 성공·실패하는 행렬 곱의 결과와 오류 출력을 확인한다.
table_product = table @ np.ones((3, 2), dtype=int)
print(f"table @ np.ones((3, 2))={table_product}")
print(f"table @ np.ones((3, 2)) shape={table_product.shape}")

try:
    incompatible_product = table @ np.ones((4, 2), dtype=int)
    print(f"table @ np.ones((4, 2))={incompatible_product}")
    print(f"table @ np.ones((4, 2)) shape={incompatible_product.shape}")
except ValueError as error:
    print(f"table @ np.ones((4, 2)) error: {error}")

# AI 초안: 여섯 덧셈 쌍의 결과 shape 또는 오류를 출력해 예측과 비교한다.
broadcast_cases = [
    (np.ones((4, 3), dtype=int), np.ones((4,), dtype=int)),
    (np.ones((4, 3), dtype=int), np.ones((4, 1), dtype=int)),
    (np.ones((4,), dtype=int), np.ones((4, 1), dtype=int)),
    (np.ones((1, 4), dtype=int), np.ones((4, 1), dtype=int)),
    (np.ones((2, 3), dtype=int), np.ones((3,), dtype=int)),
    (np.ones((2, 3), dtype=int), np.ones((4, 3), dtype=int)),
]

for left_array, right_array in broadcast_cases:
    try:
        broadcast_result = left_array + right_array
        print(f"{left_array.shape} + {right_array.shape} -> {broadcast_result.shape}")
    except ValueError as error:
        print(f"{left_array.shape} + {right_array.shape} -> ValueError: {str(error).rstrip()}")

# AI 초안: 열별 평균을 빼고 실행 후 평균과 결과 shape 및 값을 확인한다.
column_mean = np.mean(table, axis=0)
centered_table = table - column_mean
print(f"column_mean={column_mean} shape={column_mean.shape}")
print(f"table - column_mean={centered_table} shape={centered_table.shape}")

# AI 초안: 행 평균을 바로 뺄 때의 오류와 (4, 1)로 바꾼 뒤 결과 shape을 확인한다.
row_mean = np.mean(table, axis=1)
print(f"row_mean={row_mean} shape={row_mean.shape}")
try:
    row_centered_table = table - row_mean
except ValueError as error:
    print(f"table - row_mean error: {error}")

row_mean_column = row_mean.reshape(4, 1)
row_centered_table = table - row_mean_column
print(f"row_mean reshaped shape={row_mean_column.shape}")
print(f"table - row_mean reshaped shape={row_centered_table.shape}")

left_score_array = rng.integers(0, 2, size=(25, 25))
right_score_array = rng.integers(0, 2, size=(25, 25))

repeat_count = 1000
loop_start = time.perf_counter()
for _ in range(repeat_count):
    loop_score = 0
    for i in range(25):
        for j in range(25):
            loop_score += left_score_array[i][j] * right_score_array[i][j]
loop_time_ms = (time.perf_counter() - loop_start) * 1000 / repeat_count

array_start = time.perf_counter()
for _ in range(repeat_count):
    array_score = np.sum(left_score_array * right_score_array)
array_time_ms = (time.perf_counter() - array_start) * 1000 / repeat_count

print(f"loop_score={loop_score} array_score={array_score}")
print(f"loop {loop_time_ms:.4f} ms / array {array_time_ms:.4f} ms ({repeat_count}회 평균)")

# AI 초안: 실행할 때마다 같은 배열이 출력되는지와 shape을 확인한다.
bonus_rng = np.random.default_rng(42)
bonus_array = bonus_rng.integers(0, 10, size=(4, 3, 2))
print(f"bonus_array={bonus_array} shape={bonus_array.shape}")

# AI 초안: 축별 평균의 값과 shape을 출력해 예측과 비교한다.
bonus_mean_axis0 = np.mean(bonus_array, axis=0)
bonus_mean_axis1 = np.mean(bonus_array, axis=1)
bonus_mean_axis2 = np.mean(bonus_array, axis=2)
print(f"axis=0 mean={bonus_mean_axis0} shape={bonus_mean_axis0.shape}")
print(f"axis=1 mean={bonus_mean_axis1} shape={bonus_mean_axis1.shape}")
print(f"axis=2 mean={bonus_mean_axis2} shape={bonus_mean_axis2.shape}")
