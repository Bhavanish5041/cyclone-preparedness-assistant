"""Health-gated Blue-Green deployment controller with deterministic traffic switching and rollback."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from scripts.deploy_production import is_immutable_image_tag

logger = logging.getLogger("blue_green_release")

SlotName = Literal["blue", "green"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_BLUE_PATH = PROJECT_ROOT / "deployment" / "nginx" / "upstream_blue.inc"
UPSTREAM_GREEN_PATH = PROJECT_ROOT / "deployment" / "nginx" / "upstream_green.inc"


def other_slot(slot: SlotName) -> SlotName:
    """Return the complementary deployment slot."""
    return "green" if slot == "blue" else "blue"


@dataclass
class SlotState:
    """Recorded state for one Blue or Green API application slot."""

    slot: SlotName
    image_tag: Optional[str] = None
    health_status: str = "UNKNOWN"
    ready: bool = False
    deployed_at_utc: Optional[str] = None


@dataclass
class BlueGreenState:
    """Persistent state of the Blue-Green deployment topology."""

    active_slot: SlotName = "blue"
    previous_healthy_slot: Optional[SlotName] = None
    slots: Dict[str, SlotState] = field(
        default_factory=lambda: {
            "blue": SlotState(slot="blue", health_status="UNKNOWN", ready=False),
            "green": SlotState(slot="green", health_status="UNKNOWN", ready=False),
        }
    )
    release_history: List[Dict[str, Any]] = field(default_factory=list)


DeploySlotFn = Callable[[SlotName, str], Tuple[bool, str]]
HealthProbeFn = Callable[[SlotName], Tuple[bool, Dict[str, Any]]]
SwitchUpstreamFn = Callable[[SlotName, Path], Tuple[bool, str]]


def default_upstream_switch(target_slot: SlotName, active_upstream_path: Path) -> Tuple[bool, str]:
    """Render target slot's upstream config atomically to active_upstream_path without modifying live Nginx."""
    src_file = UPSTREAM_BLUE_PATH if target_slot == "blue" else UPSTREAM_GREEN_PATH
    if not src_file.is_file():
        return False, f"Upstream template missing: {src_file}"
    active_upstream_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = active_upstream_path.with_suffix(".tmp")
    shutil.copyfile(src_file, tmp_path)
    tmp_path.replace(active_upstream_path)
    return True, f"Rendered {src_file.name} -> {active_upstream_path}"


class BlueGreenReleaseController:
    """Manages Blue-Green standby deployment, health-gated cutover, and safe rollback."""

    def __init__(
        self,
        *,
        state_path: Path,
        active_upstream_path: Path,
    ) -> None:
        self.state_path = Path(state_path)
        self.active_upstream_path = Path(active_upstream_path)

    def load_state(self) -> BlueGreenState:
        """Load persisted Blue-Green state or initialize clean Blue baseline."""
        if not self.state_path.is_file():
            return BlueGreenState()
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        slots_raw = raw.get("slots", {})
        slots: Dict[str, SlotState] = {}
        for sname in ("blue", "green"):
            entry = slots_raw.get(sname) or {}
            slots[sname] = SlotState(
                slot=sname,  # type: ignore[arg-type]
                image_tag=entry.get("image_tag"),
                health_status=str(entry.get("health_status", "UNKNOWN")),
                ready=bool(entry.get("ready", False)),
                deployed_at_utc=entry.get("deployed_at_utc"),
            )
        return BlueGreenState(
            active_slot=raw.get("active_slot", "blue"),
            previous_healthy_slot=raw.get("previous_healthy_slot"),
            slots=slots,
            release_history=list(raw.get("release_history", [])),
        )

    def save_state(self, state: BlueGreenState) -> None:
        """Persist Blue-Green topology state atomically."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_slot": state.active_slot,
            "previous_healthy_slot": state.previous_healthy_slot,
            "slots": {k: asdict(v) for k, v in state.slots.items()},
            "release_history": state.release_history[-50:],
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def plan_release(self, target_image_tag: str) -> Dict[str, Any]:
        """Validate immutable release tag and identify active vs standby slots."""
        if not is_immutable_image_tag(target_image_tag):
            raise ValueError(
                f"Rejected mutable or invalid release tag {target_image_tag!r}. "
                "Must match immutable format (e.g. 'sha-...' or 'vX.Y.Z')."
            )
        state = self.load_state()
        standby = other_slot(state.active_slot)
        return {
            "active_slot": state.active_slot,
            "standby_slot": standby,
            "target_image_tag": target_image_tag,
            "previous_slot_preserved": True,
        }

    def execute_cutover(
        self,
        *,
        target_image_tag: str,
        deploy_slot_fn: DeploySlotFn,
        health_probe_fn: HealthProbeFn,
        switch_upstream_fn: Optional[SwitchUpstreamFn] = None,
        routed_probe_fn: Optional[Callable[[SlotName], Tuple[bool, Dict[str, Any]]]] = None,
        author: str = "release_controller",
    ) -> Dict[str, Any]:
        """Deploy into standby slot, enforce health/ready gate, switch traffic, and auto-rollback on error."""
        plan = self.plan_release(target_image_tag)
        state = self.load_state()
        prev_slot: SlotName = state.active_slot
        standby_slot: SlotName = plan["standby_slot"]
        switch_fn = switch_upstream_fn or default_upstream_switch
        now_utc = datetime.now(timezone.utc).isoformat()

        # Step 1: Deploy new image to standby slot while leaving prev_slot untouched
        deployed_ok, deploy_msg = deploy_slot_fn(standby_slot, target_image_tag)
        if not deployed_ok:
            state.slots[standby_slot].health_status = "DEPLOY_FAILED"
            state.slots[standby_slot].ready = False
            event = {
                "timestamp_utc": now_utc,
                "action": "cutover",
                "from_slot": prev_slot,
                "target_slot": standby_slot,
                "target_image_tag": target_image_tag,
                "outcome": "ABORTED_DEPLOY_FAILED",
                "detail": deploy_msg,
                "author": author,
                "switched": False,
            }
            state.release_history.append(event)
            self.save_state(state)
            return event

        state.slots[standby_slot].image_tag = target_image_tag
        state.slots[standby_slot].deployed_at_utc = now_utc

        # Step 2: Health + readiness gate on standby before touching upstream routing
        healthy, probe_info = health_probe_fn(standby_slot)
        if not healthy:
            state.slots[standby_slot].health_status = "UNHEALTHY"
            state.slots[standby_slot].ready = False
            event = {
                "timestamp_utc": now_utc,
                "action": "cutover",
                "from_slot": prev_slot,
                "target_slot": standby_slot,
                "target_image_tag": target_image_tag,
                "outcome": "ABORTED_UNHEALTHY_STANDBY",
                "detail": "Standby failed health/readiness gate; active slot kept live with zero disruption.",
                "probe_info": probe_info,
                "author": author,
                "switched": False,
            }
            state.release_history.append(event)
            self.save_state(state)
            return event

        state.slots[standby_slot].health_status = "HEALTHY"
        state.slots[standby_slot].ready = True

        # Step 3: Atomic traffic switch
        switched_ok, switch_msg = switch_fn(standby_slot, self.active_upstream_path)
        if not switched_ok:
            event = {
                "timestamp_utc": now_utc,
                "action": "cutover",
                "from_slot": prev_slot,
                "target_slot": standby_slot,
                "target_image_tag": target_image_tag,
                "outcome": "ABORTED_UPSTREAM_SWITCH_ERROR",
                "detail": switch_msg,
                "author": author,
                "switched": False,
            }
            state.release_history.append(event)
            self.save_state(state)
            return event

        # Step 4: Post-cutover verification with automatic revert to previous healthy slot on failure
        if routed_probe_fn is not None:
            post_ok, post_info = routed_probe_fn(standby_slot)
            if not post_ok:
                switch_fn(prev_slot, self.active_upstream_path)
                state.slots[standby_slot].health_status = "DEGRADED_POST_SWITCH"
                state.slots[standby_slot].ready = False
                event = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "action": "cutover",
                    "from_slot": prev_slot,
                    "target_slot": standby_slot,
                    "target_image_tag": target_image_tag,
                    "outcome": "ROLLED_BACK_AUTOMATICALLY",
                    "detail": "Post-switch routed verification failed; traffic restored to previous healthy slot.",
                    "probe_info": post_info,
                    "author": author,
                    "switched": False,
                    "active_slot": prev_slot,
                }
                state.release_history.append(event)
                self.save_state(state)
                return event

        # Keep previous slot available & healthy for instant rollback
        state.previous_healthy_slot = prev_slot
        state.active_slot = standby_slot
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": "cutover",
            "from_slot": prev_slot,
            "target_slot": standby_slot,
            "target_image_tag": target_image_tag,
            "outcome": "CUTOVER_SUCCEEDED",
            "detail": switch_msg,
            "probe_info": probe_info,
            "author": author,
            "switched": True,
            "active_slot": standby_slot,
            "previous_healthy_slot": prev_slot,
        }
        state.release_history.append(event)
        self.save_state(state)
        return event

    def rollback_traffic(
        self,
        *,
        reason: str,
        health_probe_fn: HealthProbeFn,
        switch_upstream_fn: Optional[SwitchUpstreamFn] = None,
        author: str = "release_controller",
    ) -> Dict[str, Any]:
        """Revert traffic back to the preserved previous healthy Blue/Green slot."""
        state = self.load_state()
        target_slot = state.previous_healthy_slot or other_slot(state.active_slot)
        current_slot = state.active_slot
        switch_fn = switch_upstream_fn or default_upstream_switch

        healthy, probe_info = health_probe_fn(target_slot)
        if not healthy:
            event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "action": "rollback",
                "from_slot": current_slot,
                "to_slot": target_slot,
                "reason": reason,
                "outcome": "ROLLBACK_FAILED_TARGET_UNHEALTHY",
                "probe_info": probe_info,
                "author": author,
                "switched": False,
            }
            state.release_history.append(event)
            self.save_state(state)
            return event

        switched_ok, switch_msg = switch_fn(target_slot, self.active_upstream_path)
        if not switched_ok:
            event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "action": "rollback",
                "from_slot": current_slot,
                "to_slot": target_slot,
                "reason": reason,
                "outcome": "ROLLBACK_FAILED_SWITCH_ERROR",
                "detail": switch_msg,
                "author": author,
                "switched": False,
            }
            state.release_history.append(event)
            self.save_state(state)
            return event

        state.active_slot = target_slot
        state.previous_healthy_slot = current_slot
        state.slots[target_slot].health_status = "HEALTHY"
        state.slots[target_slot].ready = True
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": "rollback",
            "from_slot": current_slot,
            "to_slot": target_slot,
            "reason": reason,
            "outcome": "ROLLBACK_SUCCEEDED",
            "detail": switch_msg,
            "probe_info": probe_info,
            "author": author,
            "switched": True,
            "active_slot": target_slot,
        }
        state.release_history.append(event)
        self.save_state(state)
        return event
