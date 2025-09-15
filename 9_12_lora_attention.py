import numpy as np
import sys

def read():
    line1 = sys.stdin.readline().strip()
    b, d, r = map(int, line1.split())
    print(f"读取参数：b={b}, d={d}, r={r}")
    
    line2 = sys.stdin.readline().strip()
    x = np.array(list(map(float, line2.split()))).reshape(b, d)
    print(f"读取并重塑输入x（{b}x{d}）:\n{x}\n")
    
    Wq = np.array(list(map(float, sys.stdin.readline().strip().split()))).reshape(d, d)
    Wk = np.array(list(map(float, sys.stdin.readline().strip().split()))).reshape(d, d)
    Wv = np.array(list(map(float, sys.stdin.readline().strip().split()))).reshape(d, d)
    print(f"读取并重塑Wq（{d}x{d}）:\n{Wq}\n")
    print(f"读取并重塑Wk（{d}x{d}）:\n{Wk}\n")
    print(f"读取并重塑Wv（{d}x{d}）:\n{Wv}\n")
    
    if r > 0:
        # 这是我们之前怀疑的可能出错的地方：读取顺序
        A_flat = list(map(float, sys.stdin.readline().strip().split()))
        A = np.array(A_flat).reshape(r, d)
        B_flat = list(map(float, sys.stdin.readline().strip().split()))
        B = np.array(B_flat).reshape(d, r)
        
        print(f"读取并重塑A（{r}x{d}）:\n{A}\n")
        print(f"读取并重塑B（{d}x{r}）:\n{B}\n")
    else:
        A = None
        B = None
    
    x = x.astype(np.float64)
    Wq = Wq.astype(np.float64)
    Wk = Wk.astype(np.float64)
    Wv = Wv.astype(np.float64)
    if A is not None:
        A = A.astype(np.float64)
        B = B.astype(np.float64)
        
    return b, d, r, x, Wq, Wk, Wv, A, B

def softmax(x):
    x = x.astype(np.float64)
    max_vals = np.max(x, axis=1, keepdims=True)
    exp_vals = np.exp(x - max_vals)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

def lora(b,d,r,x,Wq,Wk,Wv,A,B):
    if A is not None:
        delta = B @ A
        Wq = Wq + delta
    
    
    # 第二步：计算 Q, K, V
    Q = x @ Wq.T
    K = x @ Wk.T
    V = x @ Wv.T

    print("--- Q 矩阵 ---")
    print(Q)
    print("--- K 矩阵 ---")
    print(K)
    print("--- V 矩阵 ---")
    print(V)

    score = Q @ K.T

    scaled_score = score / np.sqrt(d)
    softmax_score = softmax(scaled_score)

    result = softmax_score @ V
    
    out_result = result.flatten()
    formatted_result = [f"{val:.4f}" for val in out_result]
    return " ".join(formatted_result)

from io import StringIO

# 将 sys.stdin 替换为 StringIO，模拟输入流
def run_test(input_str):
    original_stdin = sys.stdin
    sys.stdin = StringIO(input_str)
    
    b,d,r,x,Wq,Wk,Wv,A,B = read()
    result = lora(b,d,r,x,Wq,Wk,Wv,A,B)
    
    sys.stdin = original_stdin
    return result

# --- 测试用例 1 ---
test_case_1_input = """2 5 3
-0.58 -0.52 -0.02 0.56 0.79 0.06 -0.64 -0.04 -0.20 -0.38
0.24 -0.72 -0.66 0.96 0.02 -0.43 -0.24 0.19 -0.85 -0.35 0.69 -0.09 0.99 0.21 -0.06 0.55 0.57 0.97 0.58 -0.16 0.64 0.02 -0.71 0.53 -0.90
0.07 -0.16 -0.47 -0.32 -0.92 0.13 -0.74 -0.87 0.05 0.33 0.37 0.75 0.57 0.14 -0.62 0.67 -0.62 -0.85 0.09 -0.90 0.22 0.97 -0.68 0.61 0.48
0.39 -0.74 0.84 0.21 0.44 -0.59 -0.07 -0.84 -0.70 0.86 -0.12 -0.06 0.45 -0.43 -0.09 -0.73 0.56 -0.62 0.36 -0.87 -0.97 -0.48 0.71 0.07 -0.28
0.25 0.58 -0.04 -0.94 0.45 -0.60 0.89 0.94 0.35 -0.76 -0.47 -0.40 0.10 0.23 0.25
-0.18 -0.11 0.60 0.37 0.75 0.51 -0.76 -0.39 -0.81 -0.88 -0.43 -0.88 0.15 -0.46 -0.24
"""
test_case_1_expected = "0.3499 0.0803 0.0376 -0.1791 0.3952 0.4112 0.2240 -0.0239 -0.2177 0.4478"

# --- 测试用例 2 ---
test_case_2_input = """1 3 2
0.58 -0.65 -0.63
-0.74 -0.71 0.65 0.70 -0.14 0.01 -0.84 0.20 0.25
-0.60 0.51 -0.12 -0.35 0.57 -0.38 -0.44 -0.82 0.53
0.14 0.03 -0.27 0.10 -0.12 0.85 -0.55 0.10 -0.43
0.65 0.32 -0.42 -0.62 -0.88 -0.70
-0.66 0.49 0.09 -0.21 0.48 0.41
"""
test_case_2_expected = "0.2318 -0.3995 -0.1131"

print("--- 测试用例 1 ---")
actual_output_1 = run_test(test_case_1_input)
print(f"预期输出: {test_case_1_expected}")
print(f"实际输出: {actual_output_1}")
print(f"测试通过: {actual_output_1 == test_case_1_expected}\n")

print("--- 测试用例 2 ---")
actual_output_2 = run_test(test_case_2_input)
print(f"预期输出: {test_case_2_expected}")
print(f"实际输出: {actual_output_2}")
print(f"测试通过: {actual_output_2 == test_case_2_expected}")