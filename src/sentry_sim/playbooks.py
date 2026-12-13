"""Procedural & Playbook Multi-Agent Team Director (战术板 + 程序化随机变阵 + 单车自主性格).

Provides high tactical diversity for both enemy and allied non-RL robots:
- 55% curated RMUC 2027 plays (synced 2-car rushes, flank+pin, tech-core boom, rune timing, etc.)
- 45% procedurally synthesized random plays (arbitrary sync groups, random fortress-breach sneaks,
  random multi-lane splits, random siege/rune priorities)
- Per-robot personality archetypes (berserker / tactical / opportunist / camper / chaotic)
  with live micro-improvisation, stance selection, and fire-intent selection.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from sentry_sim.map_graph import ArenaGraph
from sentry_sim.state import RobotState, TeamState, TerritoryState

ARCHETYPES = ("berserker", "tactical", "opportunist", "camper", "chaotic")

OFFENSIVE_ANCHORS = (
    "ENEMY_CENTRAL_BUFF",
    "OWN_CENTRAL_BUFF",
    "ENEMY_OUTPOST",
    "ENEMY_OUTPOST_COVER",
    "ENEMY_OUTPOST_SNIPE",
    "ENEMY_FORTRESS",
    "ENEMY_FORTRESS_COVER_N",
    "ENEMY_FORTRESS_COVER_S",
    "ENEMY_NEAR_EXIT",
    "ENEMY_TUNNEL",
    "ENEMY_TUNNEL_AMBUSH",
    "ENEMY_TRAPEZOID_EXIT",
    "ENEMY_HW_SOUTH",
    "ENEMY_HW_NORTH",
    "ENEMY_CENTRAL_FOOT",
    "ENEMY_PILLAR",
    "ENEMY_CENTRAL_PEEK_N",
    "ENEMY_CENTRAL_PEEK_S",
    "ENEMY_BASE",
    "ENEMY_BASE_FLANK",
    "ENEMY_SUPPLY_CHOKE_1",
    "ENEMY_SUPPLY_CHOKE_2",
)
DEFENSIVE_ANCHORS = (
    "OWN_BASE",
    "OWN_BASE_FLANK",
    "OWN_FORTRESS",
    "OWN_FORTRESS_COVER_N",
    "OWN_FORTRESS_COVER_S",
    "OWN_OUTPOST",
    "OWN_OUTPOST_COVER",
    "OWN_OUTPOST_SNIPE",
    "OWN_TRAPEZOID",
    "OWN_TRAPEZOID_EXIT",
    "OWN_TUNNEL_AMBUSH",
    "OWN_HW_SOUTH",
    "OWN_HW_NORTH",
    "OWN_CENTRAL_FOOT",
    "OWN_CENTRAL_BUFF",
    "OWN_PILLAR",
    "OWN_CENTRAL_PEEK_N",
    "OWN_CENTRAL_PEEK_S",
    "OWN_OOC_COVER",
)
STAGING_ANCHORS = (
    "OWN_CENTRAL_FOOT",
    "OWN_CENTRAL_RAMP",
    "OWN_NEAR_EXIT",
    "OWN_TUNNEL",
    "OWN_HW_SOUTH",
    "OWN_OUTPOST",
    "OWN_OUTPOST_COVER",
    "OWN_FORTRESS_COVER_S",
    "OWN_OOC_COVER",
)


class TeamDirector:
    """Drives non-RL robots using curated plays + procedural random plays + individual autonomy."""

    def __init__(
        self,
        team: str,
        graph: ArenaGraph,
        plays_cfg: dict,
        rng: np.random.Generator,
        skill_tier: str = "medium",
        procedural_prob: float = 0.45,
    ) -> None:
        self.team = team
        self.enemy_team = "blue" if team == "red" else "red"
        self.graph = graph
        self.curated_plays: Dict[str, dict] = plays_cfg["plays"]
        self.rng = rng
        self.skill_tier = skill_tier
        self.procedural_prob = procedural_prob

        self.active_play_name: str = ""
        self.active_play_spec: dict = {}
        self.play_elapsed_s: float = 0.0
        self.next_reassess_s: float = 20.0
        self.sync_released: bool = False
        self.sync_wait_elapsed_s: float = 0.0
        self._proc_counter: int = 0

    def _synthesize_procedural_play(
        self,
        rune_window: Optional[str] = None,
        enemy_outpost_alive: bool = True,
    ) -> Tuple[str, dict]:
        """Procedurally assemble a brand-new asymmetric team formation on the fly."""
        self._proc_counter += 1
        style = str(
            self.rng.choice(
                [
                    "split_chaos",
                    "synced_rush",
                    "fortress_sneak",
                    "heavy_push",
                    "defensive_web",
                    "rune_contest",
                    "tunnel_pincer",
                    "vantage_overwatch",
                    "base_race_cheese",
                    "xp_turtle_scale",
                ]
            )
        )
        name = f"proc_{style}_{self._proc_counter % 100}"
        assignments: Dict[str, dict] = {}
        sync_group = None

        # Heavy role
        heavy_roll = self.rng.random()
        if style == "xp_turtle_scale" or heavy_roll < 0.35:
            assignments["heavy"] = {"role": "tech_core_or_siege", "target": str(self.rng.choice(["OWN_CENTRAL_FOOT", "OWN_FORTRESS"])), "fallback": "OWN_ASSEMBLY"}
        elif heavy_roll < 0.72:
            tgt = "ENEMY_OUTPOST" if enemy_outpost_alive else "ENEMY_BASE"
            vant = str(self.rng.choice(["OWN_CENTRAL_RAMP", "ENEMY_HW_SOUTH", "OWN_CENTRAL_FOOT"]))
            assignments["heavy"] = {"role": "siege", "target": tgt, "vantage": vant}
        else:
            assignments["heavy"] = {"role": "hold", "target": str(self.rng.choice(DEFENSIVE_ANCHORS))}

        # Infantry 1 & 2 + Sentry roles
        if style == "tunnel_pincer":
            # Dual infantry exploit 2027 Far-Highland [5] + Near-Highland [6] tunnels simultaneously!
            assignments["infantry_1"] = {"role": "flank", "target": "ENEMY_OUTPOST", "via": "OWN_TUNNEL"}
            assignments["infantry_2"] = {"role": "flank", "target": "ENEMY_FORTRESS", "via": "OWN_NEAR_EXIT"}
            assignments["sentry"] = {"role": "contest_territory", "target": str(self.rng.choice(["OWN_CENTRAL_BUFF", "ENEMY_CENTRAL_BUFF"]))}
        elif style == "vantage_overwatch":
            # Claim 2027 High Vantage Point (50% def, leg/hybrid auto-fallback to trapezoid if wheel)
            assignments["infantry_1"] = {"role": "vantage_hold", "target": "OWN_VANTAGE", "fallback": "OWN_TRAPEZOID"}
            assignments["infantry_2"] = {"role": "contest_territory", "target": "ENEMY_CENTRAL_BUFF"}
            assignments["sentry"] = {"role": "push", "target": "OWN_CENTRAL_BUFF"}
        elif style == "base_race_cheese":
            # Extreme all-in tunnel base-race: ignore mid, hit outpost/fortress/base!
            assignments["infantry_1"] = {"role": "fortress_breach", "target": "ENEMY_FORTRESS", "via": "OWN_TUNNEL"}
            assignments["infantry_2"] = {"role": "siege", "target": "ENEMY_BASE" if not enemy_outpost_alive else "ENEMY_OUTPOST", "vantage": "ENEMY_NEAR_EXIT"}
            assignments["sentry"] = {"role": "push", "target": "ENEMY_BASE"}
        elif style == "xp_turtle_scale":
            # Turtle around Fortress/Outpost to scale Infantry XP safely to Lv.7-10
            assignments["infantry_1"] = {"role": "hold", "target": "OWN_FORTRESS"}
            assignments["infantry_2"] = {"role": "hold", "target": "OWN_OUTPOST"}
            assignments["sentry"] = {"role": "hold", "target": "OWN_CENTRAL_BUFF"}
        elif style == "synced_rush":
            members = list(self.rng.choice(["infantry_1", "infantry_2", "heavy"], size=2, replace=False))
            staging = str(self.rng.choice(STAGING_ANCHORS))
            rush_tgt = str(self.rng.choice(OFFENSIVE_ANCHORS))
            sync_group = {
                "members": members,
                "staging_node": staging,
                "max_wait_s": float(self.rng.uniform(4.5, 10.5)),
            }
            assignments[members[0]] = {"role": "push", "target": rush_tgt}
            assignments[members[1]] = {"role": "escort", "leader": members[0], "target": rush_tgt}
            for s in ("infantry_1", "infantry_2", "sentry"):
                if s not in assignments:
                    assignments[s] = {
                        "role": str(self.rng.choice(["contest_territory", "flank", "hold", "fortress_breach"])),
                        "target": str(self.rng.choice(OFFENSIVE_ANCHORS + DEFENSIVE_ANCHORS)),
                        "via": str(self.rng.choice(["OWN_TUNNEL", "ENEMY_RING_HIGHLAND", "OWN_CENTRAL_SLOPE"])),
                    }
        elif style == "fortress_sneak":
            # Dedicated sneaker goes straight to enemy base/fortress to force armor open!
            sneaker = str(self.rng.choice(["infantry_1", "infantry_2", "sentry"]))
            assignments[sneaker] = {
                "role": "fortress_breach",
                "target": "ENEMY_FORTRESS",
                "via": str(self.rng.choice(["OWN_TUNNEL", "ENEMY_RING_HIGHLAND"])),
            }
            for s in ("infantry_1", "infantry_2", "sentry"):
                if s not in assignments:
                    assignments[s] = {
                        "role": str(self.rng.choice(["push", "contest_territory", "siege"])),
                        "target": str(self.rng.choice(["ENEMY_OUTPOST", "ENEMY_CENTRAL_BUFF", "OWN_CENTRAL_BUFF", "ENEMY_BASE"])),
                    }
        elif style == "rune_contest" and rune_window is not None:
            runner = str(self.rng.choice(["infantry_1", "infantry_2", "sentry"]))
            assignments[runner] = {"role": "activate_rune", "target": "OWN_RUNE_ZONE", "fallback": "OWN_CENTRAL_BUFF"}
            for s in ("infantry_1", "infantry_2", "sentry"):
                if s not in assignments:
                    assignments[s] = {
                        "role": str(self.rng.choice(["hold", "push", "contest_territory"])),
                        "target": str(self.rng.choice(["ENEMY_RUNE_ZONE", "OWN_TUNNEL", "OWN_CENTRAL_BUFF", "ENEMY_CENTRAL_BUFF"])),
                    }
        elif style == "defensive_web":
            for s in ("infantry_1", "infantry_2", "sentry"):
                assignments[s] = {
                    "role": str(self.rng.choice(["hold", "contest_territory", "harass"])),
                    "target": str(self.rng.choice(DEFENSIVE_ANCHORS)),
                }
        else:
            # Fully randomized multi-lane split
            for s in ("infantry_1", "infantry_2", "sentry"):
                role = str(
                    self.rng.choice(
                        ["push", "flank", "contest_territory", "hold", "siege", "fortress_breach", "activate_rune"],
                        p=[0.24, 0.18, 0.20, 0.15, 0.10, 0.08, 0.05],
                    )
                )
                pool = OFFENSIVE_ANCHORS if role in ("push", "flank", "siege", "fortress_breach") else (OFFENSIVE_ANCHORS + DEFENSIVE_ANCHORS)
                assignments[s] = {
                    "role": role,
                    "target": "OWN_RUNE_ZONE" if role == "activate_rune" else ("ENEMY_FORTRESS" if role == "fortress_breach" else str(self.rng.choice(pool))),
                    "via": str(self.rng.choice(["OWN_TUNNEL", "ENEMY_RING_HIGHLAND", "OWN_CENTRAL_SLOPE"])),
                    "fallback": str(self.rng.choice(["OWN_CENTRAL_BUFF", "ENEMY_CENTRAL_BUFF", "OWN_OUTPOST"])),
                }

        spec = {"label": name, "assignments": assignments}
        if sync_group is not None:
            spec["sync_group"] = sync_group
        return name, spec

    def reset(self, initial_play: Optional[str] = None) -> str:
        if initial_play and initial_play in self.curated_plays:
            self.active_play_name = initial_play
            self.active_play_spec = self.curated_plays[initial_play]
        elif self.rng.random() < self.procedural_prob:
            self.active_play_name, self.active_play_spec = self._synthesize_procedural_play()
        else:
            names = list(self.curated_plays.keys())
            weights = np.array([float(self.curated_plays[k].get("weight", 1.0)) for k in names], dtype=float)
            weights /= weights.sum()
            chosen = str(self.rng.choice(names, p=weights))
            self.active_play_name = chosen
            self.active_play_spec = self.curated_plays[chosen]

        self.play_elapsed_s = 0.0
        self.next_reassess_s = float(self.rng.uniform(16.0, 38.0))
        self.sync_released = False
        self.sync_wait_elapsed_s = 0.0
        return self.active_play_name

    def _switch_play(self, new_name: str, new_spec: dict, team_state: TeamState) -> None:
        self.active_play_name = new_name
        self.active_play_spec = new_spec
        self.play_elapsed_s = 0.0
        self.next_reassess_s = float(self.rng.uniform(16.0, 38.0))
        self.sync_released = False
        self.sync_wait_elapsed_s = 0.0
        team_state.active_play = new_name
        team_state.play_elapsed_s = 0.0
        team_state.play_switches += 1

    def update_play(
        self,
        dt: float,
        match_t: float,
        duration_s: float,
        team_state: TeamState,
        enemy_state: TeamState,
        robots: Dict[str, RobotState],
        rune_window: Optional[str],
        under_base_threat: bool,
    ) -> None:
        """Event-driven + procedural stochastic dynamic play switching."""
        self.play_elapsed_s += dt
        team_state.play_elapsed_s = self.play_elapsed_s
        team_state.active_play = self.active_play_name

        own_alive = sum(1 for r in robots.values() if r.team == self.team and r.alive)
        remaining_s = duration_s - match_t

        # Reactive emergency / opportunity pivots
        if under_base_threat and self.active_play_name != "fortress_turtle_counter":
            if self.rng.random() < 0.30:
                self._switch_play("fortress_turtle_counter", self.curated_plays["fortress_turtle_counter"], team_state)
                return

        if remaining_s < 85.0 and team_state.control_degree < enemy_state.control_degree - 10.0:
            if self.active_play_name != "all_in_endgame_push" and self.rng.random() < 0.25:
                self._switch_play("all_in_endgame_push", self.curated_plays["all_in_endgame_push"], team_state)
                return

        if rune_window is not None and team_state.rune_buff_timer_s <= 0.0:
            if self.active_play_name != "rune_activation_timing" and self.rng.random() < 0.20:
                self._switch_play("rune_activation_timing", self.curated_plays["rune_activation_timing"], team_state)
                return

        if own_alive <= 2 and self.active_play_name != "fortress_turtle_counter":
            if self.rng.random() < 0.16:
                self._switch_play("fortress_turtle_counter", self.curated_plays["fortress_turtle_counter"], team_state)
                return

        # Periodic reassessment: mix procedural synthesis with curated plays!
        if self.play_elapsed_s >= self.next_reassess_s:
            if self.rng.random() < self.procedural_prob:
                pname, pspec = self._synthesize_procedural_play(
                    rune_window=rune_window,
                    enemy_outpost_alive=enemy_state.outpost_alive,
                )
                self._switch_play(pname, pspec, team_state)
                return

            candidates = list(self.curated_plays.keys())
            weights = []
            for k in candidates:
                w = float(self.curated_plays[k].get("weight", 1.0))
                if k == self.active_play_name:
                    w *= 0.30
                if k == "rune_activation_timing" and rune_window is None:
                    w *= 0.10
                if k == "tech_core_economy_boom" and (
                    team_state.tech_core_level >= 4 or team_state.tech_core_cooldown_s > 5.0
                ):
                    w *= 0.15
                if k == "all_in_endgame_push" and remaining_s > 120.0:
                    w *= 0.20
                if k in ("dual_infantry_central_rush", "dual_outpost_blitz", "heavy_siege_base_push"):
                    if team_state.rune_buff_timer_s > 5.0 or team_state.radar_double_vuln_timer_s > 3.0:
                        w *= 2.4
                if k == "fortress_turtle_counter" and enemy_state.rune_buff_timer_s > 5.0:
                    w *= 2.2
                weights.append(max(w, 0.01))

            probs = np.array(weights, dtype=float)
            probs /= probs.sum()
            chosen = str(self.rng.choice(candidates, p=probs))
            self._switch_play(chosen, self.curated_plays[chosen], team_state)

    def _check_sync_barrier(
        self, dt: float, play: dict, robots: Dict[str, RobotState]
    ) -> Optional[Tuple[List[str], int]]:
        sg = play.get("sync_group")
        if not sg or self.sync_released:
            return None

        members = list(sg["members"])
        staging_idx = self.graph.resolve_anchor(self.team, sg["staging_node"])
        staging_node = self.graph.nodes[staging_idx]
        max_wait = float(sg.get("max_wait_s", 8.0))

        alive_members = [
            robots[f"{self.team}_{slot}"]
            for slot in members
            if f"{self.team}_{slot}" in robots and robots[f"{self.team}_{slot}"].alive
        ]
        if len(alive_members) <= 1:
            self.sync_released = True
            return None

        all_staged = True
        for r in alive_members:
            if r.hp / r.max_hp < r.retreat_hp_frac + 0.1:
                continue
            if math.hypot(r.x - staging_node.x, r.y - staging_node.y) > 2.0:
                all_staged = False
                break

        self.sync_wait_elapsed_s += dt
        if all_staged or self.sync_wait_elapsed_s >= max_wait:
            self.sync_released = True
            return None

        return members, staging_idx

    def decide_actions(
        self,
        dt: float,
        team_state: TeamState,
        enemy_state: TeamState,
        robots: Dict[str, RobotState],
        territories: Dict[str, TerritoryState],
        rune_window: Optional[str],
        rune_unclaimed: bool,
        skip_slots: Optional[set] = None,
    ) -> Dict[str, Tuple[int, str, str]]:
        """Return {robot_id: (target_node_idx, stance, fire_intent)} for all controlled bots."""
        skip_slots = skip_slots or set()
        play = self.active_play_spec
        assignments = play["assignments"]
        sync_info = self._check_sync_barrier(dt, play, robots)

        actions: Dict[str, Tuple[int, str, str]] = {}
        own_supply = self.graph.resolve_anchor(self.team, "OWN_SUPPLY")
        own_base = self.graph.resolve_anchor(self.team, "OWN_BASE")
        own_assembly = self.graph.resolve_anchor(self.team, "OWN_ASSEMBLY")
        own_outpost = self.graph.resolve_anchor(self.team, "OWN_OUTPOST")
        own_rune = self.graph.resolve_anchor(self.team, "OWN_RUNE_ZONE")
        enemy_base = self.graph.resolve_anchor(self.team, "ENEMY_BASE")

        for slot in ("heavy", "infantry_1", "infantry_2", "sentry"):
            if slot in skip_slots:
                continue
            rid = f"{self.team}_{slot}"
            r = robots[rid]
            if not r.alive:
                actions[rid] = (own_supply, "mobile", "combat")
                continue

            # 0. Official RMUC Weakened state: MUST drive back to OWN_SUPPLY immediately to unlock!
            if r.weakened:
                actions[rid] = (own_supply, "mobile", "interact")
                continue

            # 1. Heavy robot must finish initial 42mm modular assembly first at OWN_BASE
            if r.robot_class == "heavy" and r.assembly_remaining_s > 0.0:
                actions[rid] = (own_base, "defense", "interact")
                continue

            # 2. Survival / gold-aware resupply check (never deadlock at supply when team gold is empty!)
            at_supply = r.current_node_idx == own_supply and not r.is_moving
            low_hp = (r.hp / r.max_hp) < (0.78 if at_supply else r.retreat_hp_frac)
            if r.robot_class == "heavy":
                # Heavy prioritizes Tech Core natural economy; only buys 42mm when team has spare gold
                can_buy_ammo = team_state.gold >= 120.0 and (team_state.tech_core_cooldown_s > 0.0 or team_state.tech_core_level >= 3)
                low_ammo = can_buy_ammo and ((r.ammo / r.ammo_max) < (0.35 if at_supply else 0.12))
            else:
                can_buy_ammo = (not r.finite_match_ammo) and (team_state.gold >= 15.0)
                low_ammo = can_buy_ammo and ((r.ammo / r.ammo_max) < (0.45 if at_supply else r.retreat_ammo_frac))
            if low_hp or low_ammo:
                # If only needing ammo and own outpost buff is active & closer, buy ammo at outpost frontline!
                if (
                    low_ammo
                    and not low_hp
                    and team_state.outpost_alive
                    and team_state.outpost_owner == self.team
                    and team_state.outpost_buff_disabled_timer_s <= 0.0
                    and self.graph.shortest_cost(r.current_node_idx, own_outpost, r.capabilities)
                    < self.graph.shortest_cost(r.current_node_idx, own_supply, r.capabilities)
                ):
                    actions[rid] = (own_outpost, "mobile", "combat")
                else:
                    actions[rid] = (own_supply, "mobile", "interact")
                continue

            # 3. Opportunistic RMUC 2027 outpost rebuild via territory capture when outpost is down
            if (
                not team_state.outpost_alive
                and territories[f"{self.team}_outpost_territory"].controller != self.team
                and slot in ("sentry", "infantry_1")
            ):
                actions[rid] = (own_outpost, "defense", "combat")
                continue

            # 3.5. Smart Tactical Utility Layer (Sentry-Led Ally Synergy + Smart Anti-Camping Enemy AI)
            smart_act = self._smart_tactical_override(
                r, slot, team_state, enemy_state, robots, rune_window, rune_unclaimed
            )
            if smart_act is not None:
                actions[rid] = smart_act
                continue

            # 4. Individual Personality Improvisation (adds unpredictable real-match variance!)
            if r.improv_timer_s > 0.0:
                r.improv_timer_s = max(0.0, r.improv_timer_s - dt)
                if r.improv_node_idx is not None:
                    imp_intent = "siege" if r.improv_node_idx == enemy_base else "combat"
                    imp_stance = "attack" if r.archetype == "berserker" else "mobile"
                    actions[rid] = (r.improv_node_idx, imp_stance, imp_intent)
                    continue
                r.improv_node_idx = None

            if r.archetype == "chaotic" and self.rng.random() < 0.07:
                # Chaotic robot breaks formation for 7-16s to roam a random tactical point
                r.improv_node_idx = int(self.rng.integers(0, self.graph.num_nodes))
                r.improv_timer_s = float(self.rng.uniform(7.0, 16.0))
                actions[rid] = (r.improv_node_idx, str(self.rng.choice(["mobile", "attack", "defense"])), str(self.rng.choice(["combat", "siege"])))
                continue

            if r.archetype == "opportunist":
                # Opportunistically snag open rune if nearby and unclaimed
                if rune_window is not None and rune_unclaimed and r.robot_class in ("infantry", "sentry"):
                    if self.graph.shortest_cost(r.current_node_idx, own_rune, r.capabilities) < 11.0 and self.rng.random() < 0.18:
                        r.improv_node_idx = own_rune
                        r.improv_timer_s = 9.0
                        actions[rid] = (own_rune, "defense", "interact")
                        continue
                # Opportunistically sneak into enemy fortress to force base armor open
                if (not enemy_state.base_armor_open and enemy_state.base_force_open_timer_s <= 0.0) and len(r.capabilities) > 0:
                    if self.rng.random() < 0.04:
                        r.improv_node_idx = enemy_base
                        r.improv_timer_s = 12.0
                        actions[rid] = (enemy_base, "mobile", "interact")
                        continue

            # 5. Sync group staging barrier
            if sync_info is not None and slot in sync_info[0]:
                actions[rid] = (sync_info[1], "mobile", "combat")
                continue

            # 6. Execute assigned atomic role
            spec = assignments.get(slot, {"role": "contest_territory", "target": "OWN_CENTRAL_BUFF"})
            role = spec["role"]
            tgt = self._resolve_role_target(
                r, role, spec, team_state, enemy_state, robots, territories, rune_window, rune_unclaimed
            )
            stance, intent = self._pick_stance_and_intent(r, role, tgt, enemy_state)
            actions[rid] = (tgt, stance, intent)

        # Official RMUC 2027 Table 7-4 (R57): enforce unilateral forbidden zones for ALL non-RL bots!
        forbid_tag = f"forbidden_{self.team}"
        safe_fallback = self.graph.resolve_anchor(self.team, "OWN_CENTRAL_BUFF")
        for rid, (tgt, stance, intent) in list(actions.items()):
            if forbid_tag in self.graph.nodes[tgt].tags:
                actions[rid] = (safe_fallback, stance, intent)

        return actions

    def _smart_tactical_override(
        self,
        r: RobotState,
        slot: str,
        team_state: TeamState,
        enemy_state: TeamState,
        robots: Dict[str, RobotState],
        rune_window: Optional[str],
        rune_unclaimed: bool,
    ) -> Optional[Tuple[int, str, str]]:
        """Gives non-RL infantry/heavy genuine battlefield intelligence AND lets allies rally around Sentry plays."""
        # A. Sentry-Led Playmaking Coordination (allies follow Sentry's initiative according to ally_coop_rate!)
        own_sentry = robots.get(f"{self.team}_sentry")
        if slot != "sentry" and own_sentry is not None and own_sentry.alive and not own_sentry.weakened:
            coop = team_state.ally_coop_rate
            enemy_base_idx = self.graph.resolve_anchor(self.team, "ENEMY_BASE")
            enemy_outpost_idx = self.graph.resolve_anchor(self.team, "ENEMY_OUTPOST")
            own_rune_idx = self.graph.resolve_anchor(self.team, "OWN_RUNE_ZONE")

            # 1. Sentry breaching enemy fortress -> allies surge to capitalize on base armor opening!
            if own_sentry.target_node_idx == enemy_base_idx or own_sentry.current_node_idx == enemy_base_idx:
                if self.rng.random() < coop * 0.65:
                    vantage = self.graph.resolve_anchor(self.team, "ENEMY_HIGHWAY_MID" if slot == "heavy" else "ENEMY_BASE")
                    return (vantage, "attack", "siege")

            # 2. Sentry sieging enemy outpost -> nearby ally focuses outpost too!
            if own_sentry.fire_intent == "siege" and own_sentry.target_node_idx == enemy_outpost_idx and enemy_state.outpost_alive:
                if self.rng.random() < coop * 0.55:
                    vantage = self.graph.resolve_anchor(self.team, "OWN_CENTRAL_SLOPE" if slot == "heavy" else "ENEMY_OUTPOST")
                    return (vantage, "attack", "siege")

            # 3. Sentry activating rune -> nearest infantry screens flank!
            if rune_window is not None and rune_unclaimed and own_sentry.target_node_idx == own_rune_idx and slot == "infantry_1":
                if self.rng.random() < coop * 0.70:
                    return (self.graph.resolve_anchor(self.team, "OWN_TUNNEL"), "defense", "combat")

            # 4. Sentry flanking deep in enemy territory -> ally pushes opposite lane for a 2-front pincer!
            mid_x = self.graph.symmetry_center[0]
            sentry_deep = (own_sentry.x > mid_x + 2.5) if self.team == "red" else (own_sentry.x < mid_x - 2.5)
            if sentry_deep and slot == "infantry_2" and self.rng.random() < coop * 0.35:
                pincer_tgt = self.graph.resolve_anchor(self.team, "ENEMY_CENTRAL_BUFF")
                return (pincer_tgt, "attack", "combat")

        # B. Smart Enemy/Ally Battlefield Reactions (anti-camping focus fire & buff respect)
        if r.archetype == "chaotic":
            return None

        # 1. Respect enemy Large Rune or Double-Vulnerability window: fall back to cover instead of feeding
        if (enemy_state.rune_active_type == "large" or enemy_state.radar_double_vuln_timer_s > 4.0) and team_state.rune_buff_timer_s <= 0.0:
            if r.archetype != "berserker" and self.rng.random() < 0.35:
                safe_anchor = "OWN_BASE" if not team_state.outpost_alive else "OWN_RING_HIGHLAND"
                return (self.graph.resolve_anchor(self.team, safe_anchor), "defense", "combat")

        # 2. Anti-Camping & Dynamic Counter-Sentry AI (Lv.6+ Sentry-Hunter + Deep Pinch + Opposite-Lane Punish)
        opp_sentry = robots.get(f"{self.enemy_team}_sentry")
        if opp_sentry is not None and opp_sentry.alive and not opp_sentry.weakened:
            opp_node = self.graph.nodes[opp_sentry.current_node_idx]
            mid_x = self.graph.symmetry_center[0]
            opp_deep_in_our_half = (opp_sentry.x < mid_x - 2.0) if self.team == "red" else (opp_sentry.x > mid_x + 2.0)

            # 2a. High-Level Infantry (Lv.6+) actively hunts enemy Sentry 1v1 or in pair!
            if r.robot_class == "infantry" and r.level >= 6 and (r.hp / r.max_hp) > 0.60:
                if math.isfinite(self.graph.shortest_cost(r.current_node_idx, opp_node.idx, r.capabilities)):
                    if self.rng.random() < 0.35:
                        return (opp_node.idx, "attack", "combat")

            # 2b. 2-Bot Pinch when enemy Sentry overextends deep into our half!
            if opp_deep_in_our_half and slot in ("infantry_1", "infantry_2") and (r.hp / r.max_hp) > 0.55:
                if math.isfinite(self.graph.shortest_cost(r.current_node_idx, opp_node.idx, r.capabilities)):
                    if self.rng.random() < 0.32:
                        return (opp_node.idx, "attack", "combat")

            # 2c. Anti-Central-Highland / Anti-Outpost camping counterplay
            if "central_highland" in opp_node.tags and slot in ("infantry_1", "infantry_2"):
                if (r.hp / r.max_hp) > 0.65 and self.rng.random() < 0.28:
                    flank_anchor = "OWN_CENTRAL_FOOT" if slot == "infantry_1" else "OWN_CENTRAL_RAMP"
                    return (self.graph.resolve_anchor(self.team, flank_anchor), "attack", "combat")
            if opp_node.idx == self.graph.resolve_anchor(self.team, "ENEMY_OUTPOST") and slot == "infantry_2":
                if (r.hp / r.max_hp) > 0.65 and self.rng.random() < 0.25:
                    punish = "OWN_CENTRAL_BUFF" if self.rng.random() < 0.6 else "ENEMY_CENTRAL_BUFF"
                    return (self.graph.resolve_anchor(self.team, punish), "mobile", "combat")

        # 3. Opportunistic base finish when enemy base armor is forced open!
        if enemy_state.base_force_open_timer_s > 5.0 and slot in ("heavy", "infantry_1"):
            if self.rng.random() < 0.45:
                vantage = self.graph.resolve_anchor(self.team, "ENEMY_HIGHWAY_MID" if slot == "heavy" else "ENEMY_BASE")
                return (vantage, "attack", "siege")

        return None

    def _pick_stance_and_intent(
        self, r: RobotState, role: str, target_idx: int, enemy_state: TeamState
    ) -> Tuple[str, str]:
        if role == "activate_rune":
            return "defense", "interact"
        if role == "fortress_breach":
            at_eb = target_idx == r.current_node_idx
            return ("defense" if at_eb else "mobile"), ("siege" if enemy_state.base_force_open_timer_s > 0 else "interact")
        if role in ("siege", "siege_or_hold"):
            return ("attack" if r.archetype == "berserker" else "mobile"), "siege"
        if role == "hold":
            return ("defense" if r.archetype in ("camper", "tactical") else "attack"), "combat"
        if role == "push":
            intent = "siege" if (r.archetype == "berserker" and self.rng.random() < 0.35) else "combat"
            return ("attack" if not r.is_moving else "mobile"), intent
        if r.archetype == "camper":
            return "defense", "combat"
        return "mobile", "combat"

    def _resolve_role_target(
        self,
        r: RobotState,
        role: str,
        spec: dict,
        team_state: TeamState,
        enemy_state: TeamState,
        robots: Dict[str, RobotState],
        territories: Dict[str, TerritoryState],
        rune_window: Optional[str],
        rune_unclaimed: bool,
    ) -> int:
        own_assembly = self.graph.resolve_anchor(self.team, "OWN_ASSEMBLY")

        if role == "vantage_hold":
            if "JUMP_HIGHLAND" in r.capabilities:
                return self.graph.resolve_anchor(self.team, "OWN_VANTAGE")
            return self.graph.resolve_anchor(self.team, spec.get("fallback", "OWN_TRAPEZOID"))

        if role == "tech_core":
            can_next = team_state.tech_core_level < team_state.tech_core_cap_level and not (team_state.tech_core_level == 3 and team_state.tech_core_lv4_failed)
            if can_next and team_state.tech_core_cooldown_s <= 0.0:
                return own_assembly
            return self.graph.resolve_anchor(self.team, spec.get("fallback", "OWN_HIGHWAY_MID"))

        if role in ("tech_core_or_siege", "tech_core_or_hold"):
            can_next = team_state.tech_core_level < team_state.tech_core_cap_level and not (team_state.tech_core_level == 3 and team_state.tech_core_lv4_failed)
            if (
                r.robot_class == "heavy"
                and can_next
                and team_state.tech_core_cooldown_s <= 0.0
                and r.hp / r.max_hp > 0.55
            ):
                return own_assembly
            return self.graph.resolve_anchor(self.team, spec.get("target", "OWN_HIGHWAY_MID"))

        if role == "activate_rune":
            if rune_window is not None and rune_unclaimed and team_state.rune_buff_timer_s <= 0.0:
                return self.graph.resolve_anchor(self.team, "OWN_RUNE_ZONE")
            return self.graph.resolve_anchor(self.team, spec.get("fallback", "OWN_CENTRAL_BUFF"))

        if role == "fortress_breach":
            via = spec.get("via")
            eb = self.graph.resolve_anchor(self.team, "ENEMY_FORTRESS")
            if via and len(r.capabilities) > 0:
                mid_x = self.graph.symmetry_center[0]
                on_own_half = (r.x < mid_x) if self.team == "red" else (r.x > mid_x)
                if on_own_half:
                    return self.graph.resolve_anchor(self.team, via)
            return eb

        if role == "escort":
            leader_slot = spec.get("leader", "infantry_1")
            leader = robots.get(f"{self.team}_{leader_slot}")
            if leader is not None and leader.alive:
                return leader.target_node_idx
            return self.graph.resolve_anchor(self.team, spec.get("target", "OWN_CENTRAL_BUFF"))

        if role == "flank":
            via_anchor = spec.get("via")
            tgt_idx = self.graph.resolve_anchor(self.team, spec["target"])
            if via_anchor and len(r.capabilities) > 0:
                via_idx = self.graph.resolve_anchor(self.team, via_anchor)
                via_node = self.graph.nodes[via_idx]
                if math.hypot(r.x - via_node.x, r.y - via_node.y) > 2.2 and r.current_node_idx != tgt_idx:
                    mid_x = self.graph.symmetry_center[0]
                    on_own_half = (r.x < mid_x) if self.team == "red" else (r.x > mid_x)
                    if on_own_half:
                        return via_idx
            return tgt_idx

        if role in ("siege", "siege_or_hold"):
            if enemy_state.outpost_alive and spec.get("target") == "ENEMY_BASE":
                return self.graph.resolve_anchor(self.team, "OWN_CENTRAL_SLOPE")
            vantage = spec.get("vantage", spec.get("target", "OWN_HIGHWAY_MID"))
            return self.graph.resolve_anchor(self.team, vantage)

        if role == "contest_territory":
            own_terr = territories[f"{self.team}_outpost_territory"]
            enemy_terr = territories[f"{self.enemy_team}_outpost_territory"]
            if own_terr.controller != self.team:
                b0, b1 = own_terr.buff_node_indices
                return b0 if self.graph.shortest_cost(r.current_node_idx, b0, r.capabilities) <= self.graph.shortest_cost(r.current_node_idx, b1, r.capabilities) else b1
            if enemy_terr.controller != self.team:
                b0, b1 = enemy_terr.buff_node_indices
                return b0 if self.graph.shortest_cost(r.current_node_idx, b0, r.capabilities) <= self.graph.shortest_cost(r.current_node_idx, b1, r.capabilities) else b1
            return self.graph.resolve_anchor(self.team, spec.get("target", "OWN_CENTRAL_BUFF"))

        return self.graph.resolve_anchor(self.team, spec.get("target", "OWN_CENTRAL_BUFF"))
