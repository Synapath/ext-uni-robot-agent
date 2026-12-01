"""End-to-end CaP validation for post-ACK local_guards, receipt mapping, and motion lock; CPU only."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from uni_robot_agent.execution.code_as_policy import Robot, ToolCallError
from uni_robot_agent.execution.code_as_policy.bridge import CodePolicyBridge
from uni_robot_agent.execution.replanning import ReplanningToolExecutor
from uni_robot_agent.execution.scheduler import ToolExecutionPolicy
from uni_robot_agent.services.actor.contracts import ActorObservation, NumericChunk, PredictReply
from uni_robot_agent.services.environment.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    Pose,
    StepReceipt,
)
from uni_robot_agent.tools.hybrid.contracts import HybridCapabilities, Proposal, StepOutcome
from uni_robot_agent.tools.hybrid.provider import HybridTools, tool_policies as hybrid_policies
from uni_robot_agent.tools.hybrid.reviewer import ChunkReviewer
from uni_robot_agent.tools.toolkit import ToolOutput, ToolSpec, Toolkit, bind_tools, schema


def _make_state(step: int, version: int, *, left_pos=(0.0, 0.0, 0.1), right_pos=(0.2, 0.0, 0.1),
                left_gap=0.04, right_gap=0.04, left_force=None, ended=False) -> EnvironmentState:
    left_meta = {"gripper_opening_m": left_gap}
    if left_force is not None:
        left_meta["force_n"] = left_force
    return EnvironmentState(
        arms={
            "left": ArmState(control_pose=Pose(position=left_pos, quaternion=(1.0, 0.0, 0.0, 0.0)),
                             joints=[0.0] * 6, gripper=min(1.0, max(0.0, left_gap / 0.08)),
                             gripper_command=0.5, metadata=left_meta),
            "right": ArmState(control_pose=Pose(position=right_pos, quaternion=(1.0, 0.0, 0.0, 0.0)),
                              joints=[0.0] * 6, gripper=min(1.0, max(0.0, right_gap / 0.08)),
                              gripper_command=0.5, metadata={"gripper_opening_m": right_gap}),
        },
        state_version=version,
        native_steps=step,
        ended=ended,
    )


class _FakeEnv:
    def __init__(self, initial_state: EnvironmentState, step_behaviors: list[dict]):
        self.state = initial_state
        self.behaviors = list(step_behaviors)
        self.dispatched: list[dict] = []
        self.uncertain = False
        self.snapshot_seq = 0

    def capture(self, request=None):
        self.snapshot_seq += 1
        return {
            "snapshot_id": f"snap-{self.snapshot_seq}",
            "state_version": self.state.state_version,
            "native_steps": self.state.native_steps,
            "cameras": [],
            "images": {},
        }

    def step(self, row: dict, expected_state_version: int):
        assert expected_state_version == self.state.state_version, "Stale state_version dispatched"
        idx = len(self.dispatched)
        self.dispatched.append(row)
        behavior = self.behaviors[idx] if idx < len(self.behaviors) else {}
        kind = behavior.get("kind", "ok")
        if kind == "reject_zero":
            return SimpleNamespace(
                accepted=False,
                state=self.state,
                execution_outcome="none",
                stop_confirmed=behavior.get("stop_confirmed", True),
                requires_operator_recovery=behavior.get("operator_required", False),
                model_dump=lambda mode="json": {"accepted": False, "execution_outcome": "none"},
                model_copy=lambda update=None: SimpleNamespace(state=self.state, **(update or {})),
            )
        if kind == "partial":
            next_state = _make_state(self.state.native_steps + 1, self.state.state_version + 1)
            self.state = next_state
            return SimpleNamespace(
                accepted=False,
                state=next_state,
                execution_outcome="partial",
                stop_confirmed=behavior.get("stop_confirmed", True),
                requires_operator_recovery=behavior.get("operator_required", False),
                model_dump=lambda mode="json": {"accepted": False, "execution_outcome": "partial"},
                model_copy=lambda update=None: SimpleNamespace(state=next_state, **(update or {})),
            )
        if kind == "unknown":
            self.uncertain = True
            return SimpleNamespace(
                accepted=False,
                state=self.state,
                execution_outcome="unknown",
                stop_confirmed=None,
                requires_operator_recovery=behavior.get("operator_required", False),
                model_dump=lambda mode="json": {"accepted": False, "execution_outcome": "unknown"},
                model_copy=lambda update=None: SimpleNamespace(state=self.state, **(update or {})),
            )
        next_step = self.state.native_steps + 1
        next_ver = self.state.state_version + 1
        cur_left = self.state.arms["left"].control_pose.position
        cur_right = self.state.arms["right"].control_pose.position
        next_state = _make_state(
            next_step, next_ver,
            left_pos=behavior.get("left_pos", (cur_left[0] + 0.01, cur_left[1], cur_left[2])),
            right_pos=behavior.get("right_pos", cur_right),
            left_gap=behavior.get("left_gap", self.state.arms["left"].metadata["gripper_opening_m"]),
            right_gap=behavior.get("right_gap", self.state.arms["right"].metadata["gripper_opening_m"]),
            left_force=behavior.get("left_force"),
            ended=behavior.get("ended", False),
        )
        self.state = next_state
        return SimpleNamespace(
            accepted=True,
            state=next_state,
            execution_outcome=None,
            stop_confirmed=behavior.get("stop_confirmed", True),
            requires_operator_recovery=False,
            model_dump=lambda mode="json": {"accepted": True, "step": next_step},
            model_copy=lambda update=None: SimpleNamespace(state=next_state, **(update or {})),
        )


class _FakeEpisode:
    def __init__(self, env: _FakeEnv, output: Path, *, physical_hardware: bool = False):
        self.env = env
        self.state = env.state
        self.output = output
        self.storage_errors: list[str] = []
        self.instruction = "Move target cleanly."
        self.task_requirements = None
        self.latest_snapshot = None
        self.latest_feedback = None
        self.recent_observations: list[dict] = []
        self.artifact_mirror = None
        self.remaining_steps = 100
        self.description = EpisodeInfo(
            episode_id="ep-test-1",
            task="generic_skill_test",
            integration="fake_sim",
            environment=EnvironmentDescription(
                arms=[
                    ArmDescription(name="left", control_frame="base", grasp_site_description="left_ee",
                                   rotation_radius_m=0.05, control=ArmControlCapabilities(commands=["joints"])),
                    ArmDescription(name="right", control_frame="base", grasp_site_description="right_ee",
                                   rotation_radius_m=0.05, control=ArmControlCapabilities(commands=["joints"])),
                ],
                cameras=[],
                control_frequency_hz=25.0,
                max_episode_steps=200,
                metadata={"physical_hardware": physical_hardware},
            ),
        )

    def require_active(self):
        return None

    def image_paths(self, manifest):
        return {}

    def accept_primitive(self, reply):
        self.state = reply.state
        self.remaining_steps = max(0, 200 - self.state.native_steps)

    def publish(self, aggregate):
        self.latest_feedback = aggregate.feedback

    def invoke(self, handler, **arguments):
        return handler(**arguments)


class _FakeActor:
    def __init__(self, horizon: int = 10):
        self.horizon = horizon
        self.predict_calls = 0
        self.info = SimpleNamespace(
            model="fake_vla", model_id="fake-v1", runtime="cpu",
            model_config_name="fake", profile=SimpleNamespace(model_dump=lambda mode="json": {"name": "fake"}),
        )

    def predict(self, observation):
        self.predict_calls += 1
        rows = [[float(self.predict_calls), float(i)] for i in range(self.horizon)]
        pred = NumericChunk(actions=rows)
        return PredictReply(
            session_id="sess-1", request_id=f"req-{self.predict_calls}",
            sequence=self.predict_calls, model_id="fake-v1",
            checkpoint_sha256="0" * 64, profile="fake", prediction=pred,
        )


class _FakeBinding:
    name = "fake_binding"
    action_horizon = 10
    reviewer_prompt = ""
    reviewer_supported = False
    capabilities = HybridCapabilities(groups=("left", "right"), constraint_schema={}, default_actions=5, max_actions=10, default_max_chunks=1)

    def validate_scope(self, active_groups, constraints):
        return {"groups": tuple(active_groups)}

    def encode_observation(self, inputs, instruction):
        return ActorObservation(instruction=instruction, state=[], images={})

    def decode_prediction(self, prediction, manifest, images, scope):
        rows = [{"row_idx": i, "vals": row} for i, row in enumerate(prediction.actions)]
        return Proposal(rows=rows, state_version=manifest["state_version"], current_state={}, images=images,
                        raw_actions=prediction.actions, scoped_actions=prediction.actions, metadata={})

    def preview(self, proposal, environment):
        return {}

    def review_context(self, proposal, scope):
        return {}

    def validate_decision(self, decision, context, actions_per_chunk):
        return decision

    def plan(self, proposal, decision, scope):
        return list(proposal.rows[:decision["steps"]])

    def compile_row(self, row, state):
        return row

    def dispatch(self, environment, command, expected_state_version):
        return environment.step(command, expected_state_version)

    def outcome(self, reply, command):
        if reply.execution_outcome == "none":
            return StepOutcome(status="rejected", completed_samples=0, execution_started=False,
                               duration_s=0.0, stop_reason="controller_rejected")
        if reply.execution_outcome == "partial":
            return StepOutcome(status="partial", completed_samples=0, execution_started=True,
                               duration_s=0.04, stop_reason="controller_partial")
        if reply.execution_outcome == "unknown":
            return StepOutcome(status="unknown", completed_samples=0, execution_started=True,
                               duration_s=None, stop_reason="execution_unknown")
        return StepOutcome(status="completed", completed_samples=1, execution_started=True, duration_s=0.04)


def _build_cap_stack(tmp: Path, step_behaviors: list[dict], *, physical_hardware: bool = False):
    env = _FakeEnv(_make_state(0, 0), step_behaviors)
    episode = _FakeEpisode(env, tmp / "run", physical_hardware=physical_hardware)
    actor = _FakeActor(horizon=10)
    binding = _FakeBinding()
    reviewer = ChunkReviewer(enabled=False, model="", prompt_path="", validator=lambda d, c, n: d)
    hybrid = HybridTools(episode, actor=actor, binding=binding, reviewer=reviewer)

    def capture_scene():
        snap = env.capture()
        episode.latest_snapshot = snap
        return ToolOutput(success=True, extra={"snapshot_id": snap["snapshot_id"], "state_version": episode.state.state_version})

    toolkit = Toolkit()
    toolkit.register_tools(hybrid.get_tools())
    toolkit.register_tools(bind_tools(
        [ToolSpec("capture_scene", "Capture fresh snapshot.", schema({}), True)],
        provider_id="scene", handlers={"capture_scene": capture_scene},
    ))
    policies = {
        **hybrid_policies(),
        "capture_scene": ToolExecutionPolicy(resource_key="episode", return_mode="immediate",
                                             concurrency="exclusive", mutates_world=False, replan_observation=True),
    }
    executor = ReplanningToolExecutor(toolkit, policies, tool_return_mode="immediate")
    bridge = CodePolicyBridge(executor)
    url = bridge.start()
    return env, episode, actor, bridge, url


class GuardedExecutionCaPTests(unittest.TestCase):
    def test_zero_execution_rejection_preserves_no_execution_and_keeps_session_unlocked(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env, _, _, bridge, url = _build_cap_stack(tmp, [{"kind": "reject_zero"}, {"kind": "ok"}, {"kind": "ok"}])
            try:
                with Robot(url=url, image_dir=tmp / "imgs") as robot:
                    res1 = robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                                 actions_per_chunk=2, max_chunks=1)
                    self.assertTrue(res1.data["no_execution"])
                    self.assertTrue(res1.data["execution"]["no_execution"])
                    self.assertEqual(res1.data["execution"]["execution_status"], "rejected")
                    self.assertEqual(res1.data["execution"]["executed_actions"], 0)
                    self.assertNotIn("replan", res1.data)

                    # Confirmed zero execution must NOT lock motion or revoke the CaP bridge.
                    res2 = robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                                 actions_per_chunk=2, max_chunks=1)
                    self.assertEqual(res2.data["execution"]["executed_actions"], 2)
                    self.assertEqual(res2.data["execution"]["last_confirmed_step"], 2)
            finally:
                bridge.close()

    def test_normal_segment_boundary_reuses_cached_proposal(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            behaviors = [{"kind": "ok", "left_gap": 0.04} for _ in range(6)]
            env, _, actor, bridge, url = _build_cap_stack(tmp, behaviors)
            try:
                with Robot(url=url, image_dir=tmp / "imgs") as robot:
                    res1 = robot.tools.actor_act(
                        instruction="transport", active_groups=["left", "right"],
                        actions_per_chunk=3, max_chunks=1, reuse_proposal=True,
                        local_guards=[{"name": "holder_opened", "type": "gripper_open", "arm": "left",
                                       "threshold_m": 0.068, "require_prior_below_m": 0.05}],
                    )
                    ex1 = res1.data["execution"]
                    self.assertEqual(ex1["executed_actions"], 3)
                    self.assertIsNone(ex1.get("guard_event"))
                    self.assertFalse(ex1["discarded_remaining_proposal"])
                    self.assertEqual(actor.predict_calls, 1)

                    # Normal segment completion without guard trigger reuses cached proposal rows.
                    res2 = robot.tools.actor_act(
                        instruction="transport", active_groups=["left", "right"],
                        actions_per_chunk=2, max_chunks=1, reuse_proposal=True,
                        local_guards=[{"name": "holder_opened", "type": "gripper_open", "arm": "left",
                                       "threshold_m": 0.068, "require_prior_below_m": 0.05}],
                    )
                    ex2 = res2.data["execution"]
                    self.assertEqual(actor.predict_calls, 1)
                    self.assertTrue(ex2["proposal_reused"])
                    self.assertEqual(ex2["executed_actions"], 2)
                    self.assertEqual(ex2["last_confirmed_step"], 5)
            finally:
                bridge.close()

    def test_post_ack_local_guard_discards_remaining_proposal_and_forces_repredict(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Row index 2 (step 3) opens left gripper >= 0.068 (mirrors PC04 step 116 holder_opened).
            behaviors = [
                {"kind": "ok", "left_gap": 0.04},
                {"kind": "ok", "left_gap": 0.04},
                {"kind": "ok", "left_gap": 0.072},
                {"kind": "ok", "left_gap": 0.072},
                {"kind": "ok", "left_gap": 0.072},
                {"kind": "ok", "left_gap": 0.072},
            ]
            env, _, actor, bridge, url = _build_cap_stack(tmp, behaviors)
            try:
                with Robot(url=url, image_dir=tmp / "imgs") as robot:
                    res = robot.tools.actor_act(
                        instruction="transport", active_groups=["left", "right"],
                        actions_per_chunk=8, max_chunks=1, reuse_proposal=True,
                        local_guards=[{"name": "holder_opened", "type": "gripper_open", "arm": "left",
                                       "threshold_m": 0.068, "require_prior_below_m": 0.05}],
                    )
                    ex = res.data["execution"]
                    self.assertEqual(ex["executed_actions"], 3)
                    self.assertEqual(len(env.dispatched), 3)  # Remaining 5 rows were NEVER dispatched!
                    self.assertEqual(ex["stop_reason"], "local_guard:holder_opened")
                    self.assertEqual(ex["guard_event"]["arm"], "left")
                    self.assertEqual(ex["guard_event"]["step"], 3)
                    # Guard trigger MUST discard remaining proposal rows (matches cap-runtime.md contract).
                    self.assertTrue(ex["discarded_remaining_proposal"])
                    self.assertEqual(actor.predict_calls, 1)

                    # Even with reuse_proposal=True, post-guard continuation must re-observe & re-predict.
                    res2 = robot.tools.actor_act(
                        instruction="transport", active_groups=["left", "right"],
                        actions_per_chunk=2, max_chunks=1, reuse_proposal=True,
                        local_guards=[{"name": "right_opened", "type": "gripper_open", "arm": "right", "threshold_m": 0.068}],
                    )
                    ex2 = res2.data["execution"]
                    self.assertEqual(actor.predict_calls, 2)
                    self.assertFalse(ex2["proposal_reused"])
                    self.assertEqual(ex2["executed_actions"], 2)
                    self.assertEqual(ex2["last_confirmed_step"], 5)
            finally:
                bridge.close()

    def test_zone_stall_and_force_guards_trigger_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            behaviors = [
                {"kind": "ok", "left_pos": (0.01, 0.0, 0.10)},
                {"kind": "ok", "left_pos": (0.10, 0.0, 0.12)},  # Enters zone around (0.10, 0, 0.10)
                {"kind": "ok", "left_pos": (0.10, 0.0, 0.12)},  # Stall 1
                {"kind": "ok", "left_pos": (0.10, 0.0, 0.12)},  # Stall 2 -> triggers motion_stall
                {"kind": "ok", "left_pos": (0.10, 0.0, 0.11), "left_force": 18.5},  # Force trigger
            ]
            env, _, _, bridge, url = _build_cap_stack(tmp, behaviors)
            try:
                with Robot(url=url, image_dir=tmp / "imgs") as robot:
                    r_zone = robot.tools.actor_act(
                        instruction="approach", active_groups=["left", "right"], actions_per_chunk=5, max_chunks=1,
                        local_guards=[{"name": "pre_zone", "type": "ee_zone_entry", "arm": "left",
                                       "target_xyz": [0.10, 0.0, 0.10], "radius_xy_m": 0.02, "min_dz_m": 0.0, "max_dz_m": 0.05}],
                    )
                    self.assertEqual(r_zone.data["execution"]["stop_reason"], "local_guard:pre_zone")
                    self.assertEqual(r_zone.data["execution"]["executed_actions"], 2)

                    r_stall = robot.tools.actor_act(
                        instruction="approach", active_groups=["left", "right"], actions_per_chunk=5, max_chunks=1,
                        local_guards=[{"name": "stalled", "type": "motion_stall", "arm": "left",
                                       "window_steps": 2, "min_disp_m": 0.002, "min_gap_delta_m": 0.002}],
                    )
                    self.assertEqual(r_stall.data["execution"]["stop_reason"], "local_guard:stalled")
                    self.assertEqual(r_stall.data["execution"]["executed_actions"], 2)

                    r_force = robot.tools.actor_act(
                        instruction="press", active_groups=["left", "right"], actions_per_chunk=5, max_chunks=1,
                        local_guards=[{"name": "over_force", "type": "force_limit", "arm": "left", "max_force_n": 15.0}],
                    )
                    self.assertEqual(r_force.data["execution"]["stop_reason"], "local_guard:over_force")
                    self.assertEqual(r_force.data["execution"]["executed_actions"], 1)
            finally:
                bridge.close()

    def test_partial_with_confirmed_stop_requires_fresh_observation_before_resume(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            behaviors = [{"kind": "partial", "stop_confirmed": True}, {"kind": "ok"}]
            _, _, _, bridge, url = _build_cap_stack(tmp, behaviors)
            try:
                with Robot(url=url, image_dir=tmp / "imgs") as robot:
                    res = robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                                actions_per_chunk=2, max_chunks=1)
                    self.assertEqual(res.data["replan"]["phase"], "observation_required")

                    # Next motion is refused until a fresh observation snapshot is captured.
                    with self.assertRaises(ToolCallError) as ctx:
                        robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                              actions_per_chunk=1, max_chunks=1)
                    self.assertEqual(ctx.exception.result.data["reason"], "replan_required")

                    cap = robot.tools.capture_scene()
                    self.assertEqual(cap.data["replan"]["phase"], "ready_to_replan")

                    res_ok = robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                                   actions_per_chunk=1, max_chunks=1)
                    self.assertEqual(res_ok.data["execution"]["executed_actions"], 1)
            finally:
                bridge.close()

    def test_unknown_execution_and_unconfirmed_physical_stop_lock_motion_permanently(self):
        # Case A: execution_uncertain=True locks replan tracker and revokes CaP bridge.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, _, _, bridge, url = _build_cap_stack(tmp, [{"kind": "unknown"}])
            try:
                with Robot(url=url, image_dir=tmp / "imgs") as robot:
                    res = robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                                actions_per_chunk=2, max_chunks=1)
                    self.assertTrue(res.data["execution"]["execution_uncertain"])
                    self.assertEqual(res.data["replan"]["phase"], "operator_required")
                    # Even spawning a new Robot client cannot unlock a revoked uncertain session.
                with Robot(url=url, image_dir=tmp / "imgs") as robot2:
                    with self.assertRaises(Exception):
                        robot2.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                               actions_per_chunk=1, max_chunks=1)
            finally:
                bridge.close()

        # Case B: physical hardware partial with unconfirmed stop stays locked even after fresh capture_scene!
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, _, _, bridge, url = _build_cap_stack(tmp, [{"kind": "partial", "stop_confirmed": False}],
                                                    physical_hardware=True)
            try:
                with Robot(url=url, image_dir=tmp / "imgs") as robot:
                    res = robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                                actions_per_chunk=2, max_chunks=1)
                    self.assertEqual(res.data["replan"]["phase"], "operator_required")
                    cap = robot.tools.capture_scene()
                    self.assertEqual(cap.data["replan"]["phase"], "operator_required")
                    with self.assertRaises(ToolCallError) as ctx:
                        robot.tools.actor_act(instruction="move", active_groups=["left", "right"],
                                              actions_per_chunk=1, max_chunks=1)
                    self.assertEqual(ctx.exception.result.data["replan"]["phase"], "operator_required")
            finally:
                bridge.close()


if __name__ == "__main__":
    unittest.main()
