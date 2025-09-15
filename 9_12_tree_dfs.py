class TreeNode:
    def __init__(self, val = 0, left = None, right = None):
        self.val = val
        self.left = left
        self.right = right

from collections import deque
def build_tree(nodes_str):
    nodes = nodes_str.split(' ')
    if not nodes or nodes[0] == '#':
        return None
    root = TreeNode(int(nodes[0])) 
    queue = deque([root])
    i = 1
    while queue and i < len(nodes):
        current_node = queue.popleft()
        if nodes[i] != '#':
            current_node.left = TreeNode(int(nodes[i]))
            queue.append(current_node.left)
        i += 1
        if i < len(nodes) and nodes[i] != '#':
            current_node.right = TreeNode(int(nodes[i]))
            queue.append(current_node.right)
        i += 1
    return root

def find_node_and_ancestors(node,target_val,ancestors_list):
    if not node:
        return None
    ancestors_list.append(node)
    if node.val == target_val:
        return node
    found_node = find_node_and_ancestors(node.left,target_val,ancestors_list)
    if found_node:
        return found_node
    found_node = find_node_and_ancestors(node.right,target_val,ancestors_list)
    if found_node:
        return found_node
    ancestors_list.pop()
    return None

def inorder_traversal(node,result):
    if not node:
        return None
    inorder_traversal(node.left,result)
    result.append(node.val)
    inorder_traversal(node.right,result)

def solve(nodes_str, u, k):
    root = build_tree(nodes_str)
    if not root:
        return -1
    
    ancestor_nodes = []
    found_node = find_node_and_ancestors(root, u, ancestor_nodes)
    
    # 打印找到的目标节点和祖先节点列表
    print(f"目标节点 u: {u}")
    print(f"找到的目标节点: {found_node.val if found_node else None}")
    print(f"find_node_and_ancestors 返回的祖先节点（包含u）: {[node.val for node in ancestor_nodes]}")
    
    if found_node:
        ancestor_nodes.pop()
    
    ancestor_vals = [node.val for node in ancestor_nodes]

    # 打印处理后的祖先节点列表
    print(f"处理后（移除u）的祖先节点列表: {ancestor_vals}")

    if not found_node:
        return -1
        
    inorder_seq = []
    inorder_traversal(root, inorder_seq)

    # 打印中序遍历结果
    print(f"中序遍历序列: {inorder_seq}")

    pre_ancestors = []
    for node_val in inorder_seq:
        if node_val == u:
            break
        if node_val in ancestor_vals:
            pre_ancestors.append(node_val)

    # 打印最终筛选出的祖先节点
    print(f"中序遍历u之前的祖先节点列表: {pre_ancestors}")

    if k > len(pre_ancestors):
        # 打印k值和列表长度，方便判断
        print(f"k值 ({k}) 大于筛选出的祖先节点列表长度 ({len(pre_ancestors)})")
        return -1
    else:
        return pre_ancestors[k-1]


# 样例 1
print("--- 样例 1 ---")
input_str_1 = "30 15 45 7 20 35 50 # # 18 # # 40"
u1, k1 = 40, 3
expected_output_1 = -1

actual_output_1 = solve(input_str_1, u1, k1)
print(f"输入: {input_str_1}, u={u1}, k={k1}")
print(f"预期输出: {expected_output_1}")
print(f"实际输出: {actual_output_1}")
print(f"测试通过: {actual_output_1 == expected_output_1}")
print()

# 样例 2
print("--- 样例 2 ---")
input_str_2 = "10 5 15 2 7 12 18"
u2, k2 = 7, 1
expected_output_2 = 5

actual_output_2 = solve(input_str_2, u2, k2)
print(f"输入: {input_str_2}, u={u2}, k={k2}")
print(f"预期输出: {expected_output_2}")
print(f"实际输出: {actual_output_2}")
print(f"测试通过: {actual_output_2 == expected_output_2}")
