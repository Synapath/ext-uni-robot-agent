"""Task-agnostic declarative post-ACK local guards for bounded Hybrid execution."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from uni_robot_agent.services.environment.contracts import RequestRejected

SUPPORTED_GUARD_TYPES = frozenset({"gripper_open", "motion_stall", "ee_zone_entry", "force_limit"})

LOCAL_GUARDS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "type": {"type": "string", "enum": sorted(SUPPORTED_GUARD_TYPES)},
            "arm": {"type": "string", "minLength": 1},
            "threshold_m": {"type": "number"},
            "require_prior_below_m": {"type": "number"},
            "window_steps": {"type": "integer", "minimum": 1},
            "min_disp_m": {"type": "number", "minimum": 0},
            "min_gap_delta_m": {"type": "number", "minimum": 0},
            "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "radius_xy_m": {"type": "number", "minimum": 0},
            "min_dz_m": {"type": "number"},
            "max_dz_m": {"type": "number"},
            "max_force_n": {"type": "number", "minimum": 0},
            "require_sensor": {"type": "boolean"},
        },
        "required": ["type"],
        "additionalProperties": False,
    },
}


@dataclass(frozen=True)
class GuardTrigger:
    name: str
    guard_type: str
    step: int
    state_version: int
    arm: str | None
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.guard_type,
            "step": self.step,
            "state_version": self.state_version,
            "arm": self.arm,
            "evidence": dict(self.evidence),
        }


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise RequestRejected(f"local_guard field {label} must be a finite number")
    return float(value)


def validate_local_guards(raw_guards: Any) -> list[dict[str, Any]]:
    """Validate declarative local guard specifications before any physical dispatch."""
    if raw_guards is None:
        return []
    if not isinstance(raw_guards, list):
        raise RequestRejected("local_guards must be a list of guard objects")
    validated: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_guards):
        if not isinstance(raw, dict):
            raise RequestRejected(f"local_guards[{index}] must be an object")
        gtype = raw.get("type")
        if gtype not in SUPPORTED_GUARD_TYPES:
            raise RequestRejected(f"Unsupported local_guard type: {gtype!r}")
        name = raw.get("name") or f"{gtype}_{index}"
        if not isinstance(name, str) or not name.strip():
            raise RequestRejected(f"local_guards[{index}].name must be a nonempty string")
        arm = raw.get("arm", "any")
        if not isinstance(arm, str) or not arm.strip():
            raise RequestRejected(f"local_guards[{index}].arm must be a nonempty string")
        spec: dict[str, Any] = {"name": name.strip(), "type": gtype, "arm": arm.strip()}
        if gtype == "gripper_open":
            spec["threshold_m"] = _finite_float(raw.get("threshold_m"), "threshold_m")
            if raw.get("require_prior_below_m") is not None:
                spec["require_prior_below_m"] = _finite_float(raw["require_prior_below_m"], "require_prior_below_m")
        elif gtype == "motion_stall":
            window = raw.get("window_steps", 10)
            if type(window) is not int or window < 1:
                raise RequestRejected("motion_stall.window_steps must be a positive integer")
            spec["window_steps"] = window
            spec["min_disp_m"] = _finite_float(raw.get("min_disp_m", 0.005), "min_disp_m")
            spec["min_gap_delta_m"] = _finite_float(raw.get("min_gap_delta_m", 0.004), "min_gap_delta_m")
        elif gtype == "ee_zone_entry":
            target = raw.get("target_xyz")
            if not isinstance(target, (list, tuple)) or len(target) != 3:
                raise RequestRejected("ee_zone_entry.target_xyz must be a 3-element coordinate list")
            spec["target_xyz"] = tuple(_finite_float(v, "target_xyz") for v in target)
            spec["radius_xy_m"] = _finite_float(raw.get("radius_xy_m"), "radius_xy_m")
            spec["min_dz_m"] = _finite_float(raw.get("min_dz_m", -1.0), "min_dz_m")
            spec["max_dz_m"] = _finite_float(raw.get("max_dz_m", 1.0), "max_dz_m")
            if spec["min_dz_m"] > spec["max_dz_m"]:
                raise RequestRejected("ee_zone_entry.min_dz_m cannot exceed max_dz_m")
        elif gtype == "force_limit":
            spec["max_force_n"] = _finite_float(raw.get("max_force_n"), "max_force_n")
            if spec["max_force_n"] <= 0:
                raise RequestRejected("force_limit.max_force_n must be positive")
            spec["require_sensor"] = bool(raw.get("require_sensor", False))
        validated.append(spec)
    return validated


def _extract_arms(state: Any) -> dict[str, dict[str, Any]]:
    raw_arms = state.arms if hasattr(state, "arms") else state.get("arms", {})
    out: dict[str, dict[str, Any]] = {}
    for name, arm in raw_arms.items():
        if hasattr(arm, "control_pose"):
            pos = tuple(float(v) for v in arm.control_pose.position)
            meta = dict(arm.metadata or {})
            gap = meta.get("gripper_opening_m")
            gap_val = float(gap) if isinstance(gap, (int, float)) and math.isfinite(float(gap)) else float(arm.gripper)
        else:
            pos = tuple(float(v) for v in arm["control_pose"]["position"])
            meta = dict(arm.get("metadata") or {})
            gap = meta.get("gripper_opening_m")
            gap_val = float(gap) if isinstance(gap, (int, float)) and math.isfinite(float(gap)) else float(arm.get("gripper", 0.0))
        out[name] = {"pos": pos, "gap": gap_val, "metadata": meta}
    return out


def _state_fields(state: Any) -> tuple[int, int, dict[str, Any]]:
    if hasattr(state, "native_steps"):
        return int(state.native_steps), int(state.state_version), dict(state.metadata or {})
    return int(state["native_steps"]), int(state["state_version"]), dict(state.get("metadata") or {})


def _force_norm(arm_meta: dict[str, Any], state_meta: dict[str, Any]) -> float | None:
    for container in (arm_meta, state_meta):
        scalar = container.get("force_n")
        if isinstance(scalar, (int, float)) and not isinstance(scalar, bool) and math.isfinite(float(scalar)):
            return abs(float(scalar))
        vec = container.get("force_xyz_n")
        if isinstance(vec, (list, tuple)) and len(vec) == 3:
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vec):
                return math.sqrt(sum(float(v) ** 2 for v in vec))
    return None


class LocalGuardEvaluator:
    """Stateful post-ACK evaluator over confirmed EnvironmentState snapshots."""

    def __init__(self, guards: list[dict[str, Any]], initial_state: Any):
        self.guards = list(guards)
        self._seen_below: dict[tuple[int, str], bool] = {}
        self._stall_anchor: dict[int, tuple[int, dict[str, dict[str, Any]]]] = {}
        init_step, _, _ = _state_fields(initial_state)
        init_arms = _extract_arms(initial_state)
        for idx, spec in enumerate(self.guards):
            if spec["type"] == "gripper_open" and "require_prior_below_m" in spec:
                limit = spec["require_prior_below_m"]
                for arm_name, data in init_arms.items():
                    if spec["arm"] in ("any", arm_name) and data["gap"] < limit:
                        self._seen_below[(idx, arm_name)] = True
            elif spec["type"] == "motion_stall":
                self._stall_anchor[idx] = (init_step, init_arms)

    def check(self, state: Any) -> GuardTrigger | None:
        step, version, state_meta = _state_fields(state)
        arms = _extract_arms(state)
        for idx, spec in enumerate(self.guards):
            gtype = spec["type"]
            target_arm = spec["arm"]
            watched = [a for a in sorted(arms) if target_arm in ("any", a)]
            if not watched:
                continue

            if gtype == "gripper_open":
                thresh = spec["threshold_m"]
                prior = spec.get("require_prior_below_m")
                for arm_name in watched:
                    gap = arms[arm_name]["gap"]
                    if prior is not None and gap < prior:
                        self._seen_below[(idx, arm_name)] = True
                    if gap >= thresh and (prior is None or self._seen_below.get((idx, arm_name), False)):
                        return GuardTrigger(
                            name=spec["name"], guard_type=gtype, step=step, state_version=version,
                            arm=arm_name, evidence={"gripper_opening_m": round(gap, 6), "threshold_m": thresh},
                        )

            elif gtype == "motion_stall":
                anchor_step, anchor_arms = self._stall_anchor[idx]
                moved = False
                max_disp = 0.0
                max_gap_delta = 0.0
                for arm_name in watched:
                    if arm_name not in anchor_arms:
                        moved = True
                        break
                    disp = math.dist(arms[arm_name]["pos"], anchor_arms[arm_name]["pos"])
                    dgap = abs(arms[arm_name]["gap"] - anchor_arms[arm_name]["gap"])
                    max_disp = max(max_disp, disp)
                    max_gap_delta = max(max_gap_delta, dgap)
                    if disp >= spec["min_disp_m"] or dgap >= spec["min_gap_delta_m"]:
                        moved = True
                if moved:
                    self._stall_anchor[idx] = (step, arms)
                elif step - anchor_step >= spec["window_steps"]:
                    return GuardTrigger(
                        name=spec["name"], guard_type=gtype, step=step, state_version=version,
                        arm=target_arm if target_arm != "any" else None,
                        evidence={
                            "stalled_steps": step - anchor_step,
                            "window_steps": spec["window_steps"],
                            "max_disp_m": round(max_disp, 6),
                            "max_gap_delta_m": round(max_gap_delta, 6),
                        },
                    )

            elif gtype == "ee_zone_entry":
                tx, ty, tz = spec["target_xyz"]
                for arm_name in watched:
                    px, py, pz = arms[arm_name]["pos"]
                    xy = math.hypot(px - tx, py - ty)
                    dz = pz - tz
                    if xy <= spec["radius_xy_m"] and spec["min_dz_m"] <= dz <= spec["max_dz_m"]:
                        return GuardTrigger(
                            name=spec["name"], guard_type=gtype, step=step, state_version=version,
                            arm=arm_name,
                            evidence={"xy_m": round(xy, 6), "dz_m": round(dz, 6), "radius_xy_m": spec["radius_xy_m"]},
                        )

            elif gtype == "force_limit":
                for arm_name in watched:
                    norm = _force_norm(arms[arm_name]["metadata"], state_meta)
                    if norm is None:
                        if spec["require_sensor"]:
                            return GuardTrigger(
                                name=spec["name"], guard_type=gtype, step=step, state_version=version,
                                arm=arm_name, evidence={"sensor_missing": True},
                            )
                        continue
                    if norm >= spec["max_force_n"]:
                        return GuardTrigger(
                            name=spec["name"], guard_type=gtype, step=step, state_version=version,
                            arm=arm_name, evidence={"force_n": round(norm, 6), "max_force_n": spec["max_force_n"]},
                        )
        return None
