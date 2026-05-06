from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SplitRule:
    characteristic: str
    direction: str


@dataclass(frozen=True)
class TreeNode:
    splits: tuple[SplitRule, ...]

    @property
    def depth(self) -> int:
        return len(self.splits)

    @property
    def name(self) -> str:
        if not self.splits:
            return "root"
        return "__".join(f"{rule.characteristic}_{rule.direction}" for rule in self.splits)


def build_ap_tree_nodes(
    characteristics: Iterable[str],
    depth: int,
    allow_reuse: bool = True,
) -> list[TreeNode]:
    """Enumerate all intermediate and terminal nodes up to a fixed depth."""
    characteristics = list(characteristics)
    nodes: list[TreeNode] = []

    def recurse(path: tuple[SplitRule, ...], remaining: int, available: list[str]) -> None:
        if remaining == 0:
            return
        for char in available:
            next_chars = available if allow_reuse else [item for item in available if item != char]
            for direction in ("low", "high"):
                new_path = path + (SplitRule(characteristic=char, direction=direction),)
                node = TreeNode(new_path)
                nodes.append(node)
                recurse(new_path, remaining - 1, next_chars)

    recurse(tuple(), depth, characteristics)
    return nodes


def node_weight(node: TreeNode) -> float:
    return 1.0 / (2 ** node.depth) ** 0.5
