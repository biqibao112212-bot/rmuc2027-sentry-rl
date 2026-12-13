"""Capability-tagged directed 2D tactical graph and LOS raycasting for RMUC 2027."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import yaml


@dataclass(frozen=True)
class MapNode:
    idx: int
    id: str
    team: str
    x: float
    y: float
    z: float
    tags: FrozenSet[str]


@dataclass(frozen=True)
class MapEdge:
    u_idx: int
    v_idx: int
    edge_type: str
    required_caps: FrozenSet[str]
    distance_m: float
    speed_factor: float
    penalty_s: float
    grants_crossing_buff: bool
    crossing_buff_type: str = "none"  # "none", "tunnel", "fly_ramp", "highland", "highway"


@dataclass(frozen=True)
class ObstacleBox:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    height_m: float


def _segment_intersects_aabb(
    ax: float, ay: float, bx: float, by: float, box: ObstacleBox
) -> bool:
    """Slab method for 2D line-segment vs AABB intersection."""
    dx = bx - ax
    dy = by - ay
    tmin = 0.0
    tmax = 1.0

    if abs(dx) < 1e-9:
        if ax < box.x1 or ax > box.x2:
            return False
    else:
        inv_dx = 1.0 / dx
        t1 = (box.x1 - ax) * inv_dx
        t2 = (box.x2 - ax) * inv_dx
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return False

    if abs(dy) < 1e-9:
        if ay < box.y1 or ay > box.y2:
            return False
    else:
        inv_dy = 1.0 / dy
        t1 = (box.y1 - ay) * inv_dy
        t2 = (box.y2 - ay) * inv_dy
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return False

    return True


class ArenaGraph:
    """Directed multi-capability navigation graph + 2D LOS query engine."""

    def __init__(self, map_cfg: dict) -> None:
        arena = map_cfg["arena"]
        self.width_m: float = float(arena["width_m"])
        self.height_m: float = float(arena["height_m"])
        self.symmetry_center: Tuple[float, float] = (
            float(arena["symmetry_center"][0]),
            float(arena["symmetry_center"][1]),
        )

        self.nodes: List[MapNode] = []
        self.node_by_id: Dict[str, MapNode] = {}
        for idx, n in enumerate(map_cfg["nodes"]):
            node = MapNode(
                idx=idx,
                id=n["id"],
                team=n["team"],
                x=float(n["x"]),
                y=float(n["y"]),
                z=float(n.get("z", 0.0)),
                tags=frozenset(n.get("tags", [])),
            )
            self.nodes.append(node)
            self.node_by_id[node.id] = node

        self.num_nodes: int = len(self.nodes)
        self.territories: Dict[str, dict] = map_cfg["territories"]

        # Build adjacency list of directed edges
        self.adj: List[List[MapEdge]] = [[] for _ in range(self.num_nodes)]
        self.all_edges: List[MapEdge] = []
        for e in map_cfg["edges"]:
            u = self.node_by_id[e["u"]]
            v = self.node_by_id[e["v"]]
            dist = math.hypot(v.x - u.x, v.y - u.y)
            req = frozenset(e.get("required_caps", []))
            sf = float(e.get("speed_factor", 1.0))
            pen = float(e.get("penalty_s", 0.0))
            cbuff = bool(e.get("grants_crossing_buff", False))
            cbuff_type = str(e.get("crossing_buff", "none"))
            if cbuff_type != "none":
                cbuff = True
            etype = str(e.get("type", "normal"))

            fwd = MapEdge(u.idx, v.idx, etype, req, dist, sf, pen, cbuff, cbuff_type)
            self.adj[u.idx].append(fwd)
            self.all_edges.append(fwd)

            if e.get("bidir", True):
                rev = MapEdge(v.idx, u.idx, etype, req, dist, sf, pen, cbuff, cbuff_type)
                self.adj[v.idx].append(rev)
                self.all_edges.append(rev)

        self.obstacles: List[ObstacleBox] = [
            ObstacleBox(
                name=o["name"],
                x1=float(o["x1"]),
                y1=float(o["y1"]),
                x2=float(o["x2"]),
                y2=float(o["y2"]),
                height_m=float(o.get("height_m", 1.2)),
            )
            for o in map_cfg.get("obstacles", [])
        ]

        # Shortest-path cache keyed by capability frozenset
        self._sp_cache: Dict[
            FrozenSet[str], Tuple[List[List[float]], List[List[Optional[MapEdge]]]]
        ] = {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ArenaGraph":
        with open(path, "r", encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    def _compute_all_pairs(
        self, caps: FrozenSet[str]
    ) -> Tuple[List[List[float]], List[List[Optional[MapEdge]]]]:
        """Dijkstra from every node under given capability mask (normalized speed=1.0)."""
        n = self.num_nodes
        cost_mat: List[List[float]] = [[math.inf] * n for _ in range(n)]
        first_edge: List[List[Optional[MapEdge]]] = [[None] * n for _ in range(n)]

        for src in range(n):
            dist = [math.inf] * n
            prev_edge: List[Optional[MapEdge]] = [None] * n
            dist[src] = 0.0
            pq: List[Tuple[float, int]] = [(0.0, src)]

            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                for edge in self.adj[u]:
                    if not edge.required_caps.issubset(caps):
                        continue
                    # Effective cost in normalized meters (penalty_s scaled at ~2.5 m/s nominal)
                    w = (edge.distance_m / max(edge.speed_factor, 0.1)) + edge.penalty_s * 2.5
                    nd = d + w
                    if nd < dist[edge.v_idx]:
                        dist[edge.v_idx] = nd
                        prev_edge[edge.v_idx] = edge
                        heapq.heappush(pq, (nd, edge.v_idx))

            cost_mat[src] = dist
            # Reconstruct first hop edge for each dst
            for dst in range(n):
                if dst == src or prev_edge[dst] is None:
                    continue
                cur = dst
                e = prev_edge[cur]
                while e is not None and e.u_idx != src:
                    cur = e.u_idx
                    e = prev_edge[cur]
                first_edge[src][dst] = e

        return cost_mat, first_edge

    def _ensure_cached(self, caps: FrozenSet[str]) -> None:
        if caps not in self._sp_cache:
            self._sp_cache[caps] = self._compute_all_pairs(caps)

    def shortest_cost(self, src_idx: int, dst_idx: int, caps: FrozenSet[str]) -> float:
        self._ensure_cached(caps)
        return self._sp_cache[caps][0][src_idx][dst_idx]

    def next_edge(
        self, src_idx: int, dst_idx: int, caps: FrozenSet[str]
    ) -> Optional[MapEdge]:
        if src_idx == dst_idx:
            return None
        self._ensure_cached(caps)
        return self._sp_cache[caps][1][src_idx][dst_idx]

    def shortest_path_edges(
        self, src_idx: int, dst_idx: int, caps: FrozenSet[str]
    ) -> List[MapEdge]:
        self._ensure_cached(caps)
        first_edge = self._sp_cache[caps][1]
        edges: List[MapEdge] = []
        cur = src_idx
        guard = 0
        while cur != dst_idx and guard < self.num_nodes:
            e = first_edge[cur][dst_idx]
            if e is None:
                return []
            edges.append(e)
            cur = e.v_idx
            guard += 1
        return edges

    def has_los(
        self, ax: float, ay: float, az: float, bx: float, by: float, bz: float
    ) -> bool:
        """Height-aware 2D LOS check against rectangular obstacles."""
        eff_h = max(az, bz) + 0.35
        for box in self.obstacles:
            if box.height_m > eff_h and _segment_intersects_aabb(ax, ay, bx, by, box):
                return False
        return True

    def nearest_node_idx(self, x: float, y: float, exclude_tag: Optional[str] = None) -> int:
        best_i = -1
        best_d = math.inf
        for n in self.nodes:
            if exclude_tag is not None and exclude_tag in n.tags:
                continue
            d = (n.x - x) ** 2 + (n.y - y) ** 2
            if d < best_d:
                best_d = d
                best_i = n.idx
        if best_i >= 0:
            return best_i
        # Fallback only if every node carries exclude_tag
        best_i = 0
        best_d = math.inf
        for n in self.nodes:
            d = (n.x - x) ** 2 + (n.y - y) ** 2
            if d < best_d:
                best_d = d
                best_i = n.idx
        return best_i

    def resolve_anchor(self, team: str, anchor: str) -> int:
        """Resolve semantic perspective anchor (e.g. OWN_OUTPOST, ENEMY_CENTRAL_BUFF)."""
        if anchor in self.node_by_id:
            return self.node_by_id[anchor].idx

        own = "R" if team == "red" else "B"
        enemy = "B" if team == "red" else "R"

        mapping = {
            "OWN_SUPPLY": f"{own}_SUPPLY",
            "OWN_BASE": f"{own}_BASE",
            "OWN_VANTAGE": f"{own}_VANTAGE",
            "OWN_TRAPEZOID": f"{own}_TRAPEZOID",
            "OWN_TRAPEZOID_EXIT": f"{own}_TRAPEZOID_EXIT",
            "OWN_FORTRESS": f"{own}_FORTRESS",
            "OWN_HW_SOUTH": "R_HW_SOUTH" if own == "R" else "B_HW_NORTH",
            "OWN_HW_NORTH": "R_HW_NORTH" if own == "R" else "B_HW_SOUTH",
            "OWN_HIGHWAY_BUMP": "R_HW_SOUTH" if own == "R" else "B_HW_NORTH",
            "OWN_RUNE_ZONE": f"{own}_RUNE_ZONE",
            "OWN_NEAR_EXIT": f"{own}_NEAR_EXIT",
            "OWN_CENTRAL_FOOT": f"{own}_CENTRAL_FOOT",
            "OWN_OUTPOST": f"{own}_OUTPOST",
            "OWN_TUNNEL": "R_TUNNEL_SOUTH" if own == "R" else "B_TUNNEL_NORTH",
            "OWN_CENTRAL_RAMP": f"{own}_CENTRAL_RAMP",
            "OWN_CENTRAL_BUFF": f"{own}_CENTRAL_BUFF",
            "OWN_ASSEMBLY": f"{own}_ASSEMBLY",
            # v7.3 56-node tactical positions (exact 180-deg reflection between Red & Blue)
            "OWN_SUPPLY_CHOKE_1": "R_SUPPLY_CHOKE_E" if own == "R" else "B_SUPPLY_CHOKE_W",
            "OWN_SUPPLY_CHOKE_2": "R_SUPPLY_CHOKE_N" if own == "R" else "B_SUPPLY_CHOKE_S",
            "OWN_OUTPOST_COVER": "R_OUTPOST_COVER_W" if own == "R" else "B_OUTPOST_COVER_E",
            "OWN_OUTPOST_SNIPE": "R_OUTPOST_SNIPE_E" if own == "R" else "B_OUTPOST_SNIPE_W",
            "OWN_PILLAR": "R_PILLAR_NORTH" if own == "R" else "B_PILLAR_SOUTH",
            "OWN_CENTRAL_PEEK_N": "R_CENTRAL_PEEK_N" if own == "R" else "B_CENTRAL_PEEK_S",
            "OWN_CENTRAL_PEEK_S": "R_CENTRAL_PEEK_S" if own == "R" else "B_CENTRAL_PEEK_N",
            "OWN_FORTRESS_COVER_N": "R_FORTRESS_COVER_N" if own == "R" else "B_FORTRESS_COVER_S",
            "OWN_FORTRESS_COVER_S": "R_FORTRESS_COVER_S" if own == "R" else "B_FORTRESS_COVER_N",
            "OWN_BASE_FLANK": "R_BASE_FLANK_N" if own == "R" else "B_BASE_FLANK_S",
            "OWN_TUNNEL_AMBUSH": f"{own}_TUNNEL_AMBUSH",
            "OWN_OOC_COVER": f"{own}_REAR_OOC_COVER",
            # Backwards-compatible semantic aliases for playbooks/missions
            "OWN_HIGHWAY_BACK": f"{own}_FORTRESS",
            "OWN_HIGHWAY_MID": f"{own}_CENTRAL_FOOT",
            "OWN_RING_HIGHLAND": f"{own}_TRAPEZOID",
            "OWN_CENTRAL_SLOPE": f"{own}_CENTRAL_RAMP",
            "OWN_CENTRAL_EDGE": f"{own}_CENTRAL_FOOT",
            "ENEMY_SUPPLY": f"{enemy}_SUPPLY",
            "ENEMY_BASE": f"{enemy}_BASE",
            "ENEMY_VANTAGE": f"{enemy}_VANTAGE",
            "ENEMY_TRAPEZOID": f"{enemy}_TRAPEZOID",
            "ENEMY_TRAPEZOID_EXIT": f"{enemy}_TRAPEZOID_EXIT",
            "ENEMY_FORTRESS": f"{enemy}_FORTRESS",
            "ENEMY_HW_SOUTH": "R_HW_SOUTH" if enemy == "R" else "B_HW_NORTH",
            "ENEMY_HW_NORTH": "R_HW_NORTH" if enemy == "R" else "B_HW_SOUTH",
            "ENEMY_HIGHWAY_BUMP": "R_HW_SOUTH" if enemy == "R" else "B_HW_NORTH",
            "ENEMY_RUNE_ZONE": f"{enemy}_RUNE_ZONE",
            "ENEMY_NEAR_EXIT": f"{enemy}_NEAR_EXIT",
            "ENEMY_CENTRAL_FOOT": f"{enemy}_CENTRAL_FOOT",
            "ENEMY_OUTPOST": f"{enemy}_OUTPOST",
            "ENEMY_TUNNEL": "R_TUNNEL_SOUTH" if enemy == "R" else "B_TUNNEL_NORTH",
            "ENEMY_CENTRAL_RAMP": f"{enemy}_CENTRAL_RAMP",
            "ENEMY_CENTRAL_BUFF": f"{enemy}_CENTRAL_BUFF",
            "ENEMY_ASSEMBLY": f"{enemy}_ASSEMBLY",
            # v7.3 56-node enemy-side tactical positions
            "ENEMY_SUPPLY_CHOKE_1": "R_SUPPLY_CHOKE_E" if enemy == "R" else "B_SUPPLY_CHOKE_W",
            "ENEMY_SUPPLY_CHOKE_2": "R_SUPPLY_CHOKE_N" if enemy == "R" else "B_SUPPLY_CHOKE_S",
            "ENEMY_OUTPOST_COVER": "R_OUTPOST_COVER_W" if enemy == "R" else "B_OUTPOST_COVER_E",
            "ENEMY_OUTPOST_SNIPE": "R_OUTPOST_SNIPE_E" if enemy == "R" else "B_OUTPOST_SNIPE_W",
            "ENEMY_PILLAR": "R_PILLAR_NORTH" if enemy == "R" else "B_PILLAR_SOUTH",
            "ENEMY_CENTRAL_PEEK_N": "R_CENTRAL_PEEK_N" if enemy == "R" else "B_CENTRAL_PEEK_S",
            "ENEMY_CENTRAL_PEEK_S": "R_CENTRAL_PEEK_S" if enemy == "R" else "B_CENTRAL_PEEK_N",
            "ENEMY_FORTRESS_COVER_N": "R_FORTRESS_COVER_N" if enemy == "R" else "B_FORTRESS_COVER_S",
            "ENEMY_FORTRESS_COVER_S": "R_FORTRESS_COVER_S" if enemy == "R" else "B_FORTRESS_COVER_N",
            "ENEMY_BASE_FLANK": "R_BASE_FLANK_N" if enemy == "R" else "B_BASE_FLANK_S",
            "ENEMY_TUNNEL_AMBUSH": f"{enemy}_TUNNEL_AMBUSH",
            "ENEMY_OOC_COVER": f"{enemy}_REAR_OOC_COVER",
            # Backwards-compatible semantic aliases
            "ENEMY_HIGHWAY_BACK": f"{enemy}_FORTRESS",
            "ENEMY_HIGHWAY_MID": f"{enemy}_CENTRAL_FOOT",
            "ENEMY_RING_HIGHLAND": f"{enemy}_TRAPEZOID",
            "ENEMY_CENTRAL_SLOPE": f"{enemy}_CENTRAL_RAMP",
            "ENEMY_CENTRAL_EDGE": f"{enemy}_CENTRAL_FOOT",
        }
        if anchor not in mapping:
            raise KeyError(f"Unknown map anchor '{anchor}' for team '{team}'")
        return self.node_by_id[mapping[anchor]].idx
