from ap_tree.tree.build_tree import build_ap_tree_nodes, node_weight


def test_build_ap_tree_nodes_depth_two():
    nodes = build_ap_tree_nodes(["size_lag", "bm_lag"], depth=2, allow_reuse=True)
    assert len(nodes) == 20
    assert all(node.depth in {1, 2} for node in nodes)


def test_node_weight_decreases_with_depth():
    nodes = build_ap_tree_nodes(["size_lag"], depth=2)
    depth_one = next(node for node in nodes if node.depth == 1)
    depth_two = next(node for node in nodes if node.depth == 2)
    assert node_weight(depth_two) < node_weight(depth_one)
