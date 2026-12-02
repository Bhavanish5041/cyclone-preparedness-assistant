#!/usr/bin/env python3
"""Safe Blue-Green release & rollback CLI (defaults to isolated --simulate mode)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deployment.blue_green import BlueGreenReleaseController  # noqa: E402


def _run_simulation(target_tag: str, fail_health: bool = False) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ctrl = BlueGreenReleaseController(
            state_path=tmp_dir / "bg_state.json",
            active_upstream_path=tmp_dir / "upstream_slot.inc",
        )

        def sim_deploy(slot, tag):
            return True, f"Simulated deploy of {tag} into standby {slot}"

        def sim_health(slot) -> Tuple[bool, dict]:
            if fail_health and slot == "green":
                return False, {"status": "unhealthy", "ready": False}
            return True, {"status": "healthy", "dataset_loaded": True, "model_loaded": True, "ready": True}

        res = ctrl.execute_cutover(
            target_image_tag=target_tag,
            deploy_slot_fn=sim_deploy,
            health_probe_fn=sim_health,
            routed_probe_fn=sim_health,
        )
        print(json.dumps(res, indent=2))
        if res["switched"]:
            rb = ctrl.rollback_traffic(reason="Simulation verification rollback", health_probe_fn=sim_health)
            print(json.dumps(rb, indent=2))
        return 0 if (res["switched"] or fail_health) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Blue-Green release simulator and controller")
    parser.add_argument("--simulate", action="store_true", default=True, help="Run isolated temporary simulation")
    parser.add_argument("--image-tag", default="sha-62c070d", help="Immutable target image tag")
    parser.add_argument("--simulate-unhealthy", action="store_true", help="Simulate unhealthy standby cutover abort")
    args = parser.parse_args()
    return _run_simulation(target_tag=args.image_tag, fail_health=args.simulate_unhealthy)


if __name__ == "__main__":
    raise SystemExit(main())
