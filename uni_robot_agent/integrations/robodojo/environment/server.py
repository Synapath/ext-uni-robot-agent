"""Single-episode Isaac service. All simulator calls run on its main thread."""

import argparse
import math
import os
import sys
import threading
import traceback
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from pathlib import Path
from queue import Empty, Queue

from uni_robot_agent.integrations.robodojo.environment import native_compat


class _OwnerThreadBackend:
    """Marshal native backend operations onto Isaac's owner thread.

    Request workers wait for each queued operation's result while the main
    thread pumps the queue. Tool-level motion loops remain on request workers.
    """

    def __init__(self, backend):
        self.backend, self.description = backend, backend.description
        self._owner = threading.get_ident()
        self._queue = Queue()

    def _call(self, operation, *args, **kwargs):
        if threading.get_ident() == self._owner:
            return operation(*args, **kwargs)
        result = Future()
        self._queue.put((operation, args, kwargs, result))
        # Physical operations are never retried after an uncertain outcome.
        return result.result()

    def pump(self, timeout=.1):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Only the native owner thread can drain its queue")
        try:
            operation, args, kwargs, result = self._queue.get(timeout=timeout)
        except Empty:
            return
        try:
            result.set_result(operation(*args, **kwargs))
        except BaseException as error:  # noqa: BLE001 - preserve native thread failures for the request caller.
            result.set_exception(error)

    def read_state(self):
        return self._call(self.backend.read_state)

    def step_pose(self, command):
        return self._call(self.backend.step_pose, command)

    def step_joints(self, command):
        return self._call(self.backend.step_joints, command)

    def step_native(self, command):
        return self._call(self.backend.step_native, command)

    def validate_commands(self, commands, mode):
        return self._call(self.backend.validate_commands, commands, mode)

    def solve_goal_region(self, request):
        return self._call(self.backend.solve_goal_region, request)

    def preview_joints(self, commands):
        return self._call(self.backend.preview_joints, commands)

    def capture(self, cameras=None, *, high_resolution=False):
        return self._call(self.backend.capture, cameras, high_resolution=high_resolution)

    def finish(self, reason, status=None):
        return self._call(self.backend.finish, reason, status)

    def close(self):
        return self._call(self.backend.close)


@contextmanager
def _unpaced_render(sim, settings):
    """Remove the Kit wall-clock wait without changing simulated time."""
    key = "/app/runLoops/main/rateLimitEnabled"
    enabled = settings.get(key)
    if not isinstance(enabled, bool):
        raise RuntimeError("Kit render rate setting unavailable")
    before = (sim.get_physics_dt(), sim.get_rendering_dt())
    if not all(math.isfinite(dt) and dt > 0 for dt in before):
        raise RuntimeError("Fixed physics and rendering steps required")
    try:
        settings.set_bool(key, False)
        if settings.get(key) is not False or before != (sim.get_physics_dt(), sim.get_rendering_dt()):
            raise RuntimeError("Unpaced rendering would change the simulation clock")
        yield
    finally:
        settings.set_bool(key, enabled)


def _serve(adapter, args, app, *, integration="robodojo"):
    adapter.start()
    pacing = nullcontext()
    if getattr(args, "unpaced_render", False):
        import carb
        from omni.kit.loop import _loop

        loop = _loop.acquire_loop_interface()
        if not loop.get_manual_mode():
            raise RuntimeError("Unpaced rendering requires manual Kit steps")
        native = adapter.env.sim
        sim = getattr(native, "unwrapped", native).sim
        pacing = _unpaced_render(sim, carb.settings.get_settings())
    with pacing:
        _serve_started(adapter, args, app, integration=integration)


def _serve_started(adapter, args, app, *, integration):
    from uni_robot_agent.artifacts.store import ArtifactStore
    from uni_robot_agent.services.environment.contracts import EpisodeInfo
    from uni_robot_agent.services.environment.routes import build_router
    from uni_robot_agent.services.environment.service import EnvironmentService
    from uni_robot_agent.services.environment.snapshots import SnapshotStore
    from uni_robot_agent.services.hosting import HttpServer, create_app

    if getattr(args, "charger_physics", None):
        adapter.env.start_charger_retention(args.output_dir / "charger-retention.jsonl")
    owner = _OwnerThreadBackend(adapter)
    info = EpisodeInfo(episode_id=args.run_id, task=args.task, environment=owner.description,
                       integration=integration, capabilities=["motion", "capture", "joint_prefix", "preview"],
                       metadata={"task_id": args.task, "seed": args.seed,
                                 "layout_set": int(adapter.env.eval_seed),
                                 "native_reset_seed": adapter.env.get_env_seed(adapter.slot),
                                 "layout": str(args.layout),
                                 "layout_sha256": args.layout_sha256,
                                 "instruction": adapter.read_state().metadata["instruction"],
                                 "skill_namespace": "robodojo",
                                 **({"charger_physics": args.charger_physics} if getattr(args, "charger_physics", None) else {})})
    artifacts = ArtifactStore(args.output_dir)
    snapshots = SnapshotStore(
        artifacts, parallel_png=getattr(args, "parallel_snapshot_png", False),
        fast_png=getattr(args, "fast_snapshot_png", False),
    )
    service = EnvironmentService(owner, info, artifacts, snapshots=snapshots)
    try:
        service.initialize()
        server = HttpServer(create_app(build_router(service)), host=args.host, port=args.port)
    except BaseException:
        service.close(reason="initialization_failed")
        raise
    host_errors = []
    def run_host():
        try:
            server.start()
        except BaseException as error:  # noqa: BLE001 - report host startup failure without losing the thread error.
            host_errors.append(error)
    host = threading.Thread(target=run_host, name="episode-http", daemon=True)
    host.start()
    try:
        while host.is_alive() and app.is_running():
            owner.pump()
    finally:
        server.request_stop()
        while host.is_alive():
            owner.pump()
        host.join()
        # Shutdown may wait for an accepted motion; keep its native queue alive.
        closed = Future()
        def close_service():
            try:
                service.close()
                closed.set_result(None)
            except BaseException as error:  # noqa: BLE001 - shutdown must propagate native cleanup failures.
                closed.set_exception(error)
        closer = threading.Thread(target=close_service, name="episode-shutdown")
        closer.start()
        while closer.is_alive():
            owner.pump()
        closer.join()
        closed.result()
    if host_errors:
        raise RuntimeError("Episode HTTP host failed") from host_errors[0]


def main(argv=None, *, integration="robodojo", runtime=native_compat):
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-root", type=Path, help="Native RoboDojo checkout; official runs require the pinned clean source")
    parser.add_argument("--task", required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--layout-sha256", required=True)
    parser.add_argument("--layout-set", type=int, default=0)
    parser.add_argument("--continuous-recording", action="store_true")
    parser.add_argument("--fast-snapshot-png", action="store_true",
                        help="Use PNG compression level 1 for current RGB snapshots")
    parser.add_argument("--parallel-snapshot-png", action="store_true",
                        help="Encode up to three frozen camera views concurrently")
    parser.add_argument("--unpaced-render", action="store_true",
                        help="Skip Kit wall-clock pacing during fixed-step RoboDojo recording")
    parser.add_argument("--charger-physics", choices=["native", "candidate-v1"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=0,
                        help="Native reset/RNG seed; independent of the frozen --layout")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument("--ik-joint-delta-guard", action=argparse.BooleanOptionalAction, default=True,
                        help="reject native IK joint deltas above 1 rad before execution (default: on)")
    parser.add_argument("--no-depth", action="store_true",
                        help="Capture calibrated RGB only; never acquire depth images")
    parser.add_argument("--no-camera-calibration", action="store_true",
                        help="With --no-depth, capture RGB without camera intrinsics or extrinsics")
    parser.add_argument("--rgb-history-seconds", type=float, default=0.0)
    parser.add_argument("--rgb-history-hz", type=float, default=5.0)
    parser.add_argument("--direct-sim-seconds", type=float)
    parser.add_argument("--direct-wall-seconds", type=float)
    args = parser.parse_args(argv)
    if args.unpaced_render and (integration != "robodojo" or not args.continuous_recording):
        parser.error("--unpaced-render requires RoboDojo with --continuous-recording")
    try:
        native_compat.validate_seed(args.seed)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.rgb_history_seconds) or not 0 <= args.rgb_history_seconds <= 2:
        parser.error("--rgb-history-seconds must be finite and between 0 and 2")
    if not math.isfinite(args.rgb_history_hz) or not 0 < args.rgb_history_hz <= 25:
        parser.error("--rgb-history-hz must be finite and between 0 and 25")
    for value in (args.direct_sim_seconds, args.direct_wall_seconds):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error("Direct motion budgets must be finite and positive")
    if args.no_camera_calibration and not args.no_depth:
        parser.error("--no-camera-calibration requires --no-depth")
    try:
        root_options = {"continuous_recording": True} if args.continuous_recording else {}
        if args.charger_physics:
            if integration != "robodojo" or args.task != "plug_in_charger":
                parser.error("--charger-physics requires the RoboDojo plug_in_charger task")
            root_options["charger_physics"] = args.charger_physics
        native_root = runtime.resolve_native_root(args.native_root, **root_options)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.layout_set < 0:
        parser.error("--layout-set must be nonnegative")
    args.layout = args.layout.expanduser().resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ROBODOJO_RUN_ID"] = args.run_id
    os.environ["ROBODOJO_ARTIFACT_ROOT"] = str(args.output_dir / "native")
    # Both upstream trees define utils; RoboDojo must precede its embedded XPolicyLab.
    sys.path[:0] = [str(native_root), str(native_root / "XPolicyLab")]
    os.chdir(args.output_dir)
    from isaaclab.app import AppLauncher

    kit = args.output_dir / "kit"
    kit.mkdir(exist_ok=True)
    settings = {
        "/app/tokens/omni_cache": "cache",
        "/app/tokens/omni_global_cache": "global_cache",
        "/app/tokens/cache": "cache",
        "/app/tokens/appcache": "cache",
        "/UJITSO/datastore/localCachePath": "derived_data",
        "/app/userConfigPath": "user.config.json",
        "/log/file": "kit.log",
    }
    kit_args = " ".join(f"--{key}={kit / value}" for key, value in settings.items())
    if args.continuous_recording:
        from env.camera_manager.capture.render_sync import zero_delay_kit_args
        kit_args += " " + zero_delay_kit_args()
    app = None
    adapter = None
    try:
        app = AppLauncher(headless=True, enable_cameras=True, kit_args=kit_args).app
        from src.eval_client.physx_warning_monitor import get_monitor

        get_monitor().start(enabled=True)
        native_options = {"root": native_root, "seed": args.seed}
        if args.charger_physics:
            native_options["charger_physics"] = args.charger_physics
        if args.layout_set:
            native_options["layout_set"] = args.layout_set
        native = runtime.create_native(args.task, app, args.output_dir, **native_options)
        if args.continuous_recording and (
            int(native.eval_seed) != args.layout_set or list(native.env_seed_list) != [args.seed]
        ):
            raise ValueError("Native RoboDojo configuration disagrees with the layout set or simulator seed")
        adapter = runtime.create_adapter(native, args.output_dir, args.layout, args.layout_sha256,
                          episode_id=args.run_id, ik_joint_delta_guard=args.ik_joint_delta_guard, depth_enabled=not args.no_depth,
                          calibration_enabled=not args.no_camera_calibration,
                          rgb_history_seconds=args.rgb_history_seconds, rgb_history_hz=args.rgb_history_hz,
                          direct_sim_seconds=args.direct_sim_seconds, direct_wall_seconds=args.direct_wall_seconds,
                          seed=args.seed)
        if args.continuous_recording:
            adapter.recording_path = args.output_dir / "recording.jsonl"
        _serve(adapter, args, app, integration=integration)
    except BaseException:
        (args.output_dir / "server_error.txt").write_text(traceback.format_exc())
        raise
    finally:
        if adapter is not None:
            adapter.close()
        if app is not None:
            app.close()


if __name__ == "__main__":
    main()
