# NumPy shape 기록

각 식의 결과 shape를 실행 전에 예측해서 적고, 실행한 뒤 실제 shape 또는 오류와 비교한다. 예측과 실제 결과가 다르면 처음 예측을 고치지 말고 이유를 적는다.

## Shape 추적표

| 식 | 실행 전 예상 shape | 실제 shape 또는 오류 | 예측과 다르면 이유 |
|---|---|---|---|
| `table.reshape(2, 6)` | (2, 6) | (2, 6) |  |
| `table.reshape(-1)` | (12,) | (12,) |  |
| `table.T` | (3, 4) | (3, 4) |  |
| `table[:, 1]` | (1, 4) | (4,) | 결과는 1차원 열 배열이라 shape이 `(4,)`이다. |
| `table[::2, :2]` | (2, 2) | (2, 2) |  |
| `table[:, 1].T` | (4, 1) | (4,) | `table[:, 1]`이 1차원 배열이므로 `.T`를 적용해도 shape이 바뀌지 않는다. |
| `table @ np.ones((3, 2), dtype=int)` | (4, 2) | (4, 2) |  |
| `table @ np.ones((4, 2), dtype=int)` | 오류 | 오류: `ValueError` (입력 크기 4와 3이 맞지 않음) |  |

## 브로드캐스팅 예측표

각 쌍에 대해 실행 전에 덧셈 가능 여부와 결과 shape을 예측한다. 예측을 적은 뒤 실행하고 실제 결과 또는 오류를 기록한다. 총 6쌍 중 성공과 실패가 각각 2쌍 이상이 되도록 나머지 세 쌍은 직접 정한다.

| 배열 shape 쌍 | 실행 전 예측(성공 여부와 결과 shape) | 실제 결과(shape 또는 오류) | 예측과 다르면 이유 |
|---|---|---|---|
| `(4, 3) + (4,)` |  |  |  |
| `(4, 3) + (4, 1)` |  |  |  |
| `(4,) + (4, 1)` |  |  |  |
| `(1, 4) + (4, 1)` |  |  |  |
| `(2, 3) + (3,)` |  |  |  |
| `(2, 3) + (4, 3)` |  |  |  |

## 브로드캐스팅 규칙 설명

실행 결과를 확인한 뒤, shape을 비교하는 규칙을 내 말로 설명한다.

## 실행 명령과 출력

실행한 명령과 터미널에 나온 표준 출력 및 오류 메시지를 원문 그대로 붙인다.

```text
실행 명령: source .venv/bin/activate && python -u array_practice.py

출력은 `table @ np.ones((4, 2), dtype=int)`에서 중단됨.
오류: ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 4 is different from 3)

```
