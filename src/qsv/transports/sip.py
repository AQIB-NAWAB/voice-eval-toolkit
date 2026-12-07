"""LiveKit SIP outbound transport.

Places a real outbound PSTN/SIP phone call to any voice agent reachable by phone number
(E.164, e.g. ``+14155550199``) or SIP URI (e.g. ``sip:agent@example.com``) through a
LiveKit outbound SIP trunk, then bridges audio and arrival-time timeline scoring over
:class:`~qsv.transports.livekit_transport.LiveKitTransport`.

Requires the ``livekit`` (or ``sip``) extra::

    pip install "voice-eval-toolkit[livekit]"

Call flow
---------
1. Resolve configuration from ``SipConfig`` / CLI flags and environment variables
   (``LIVEKIT_URL``, ``LIVEKIT_API_KEY``, ``LIVEKIT_API_SECRET``, ``LIVEKIT_SIP_TRUNK_ID``).
2. Join the per-call LiveKit room via :class:`LiveKitTransport` and publish the caller's
   microphone track so our audio subscriber is attached before the callee answers.
3. Dial the destination into that same room with
   ``LiveKitAPI.sip.create_sip_participant(CreateSIPParticipantRequest(..., wait_until_answered=True))``.
4. Wait for the remote SIP participant's audio track and stream frames in real time.
5. On :meth:`close`, disconnect the local WebRTC session, remove the SIP participant, and
   delete the room so calls are never left hung open on the trunk.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from qsv.transports.base import CallContext, Transport
from qsv.transports.livekit_transport import LiveKitConfig, LiveKitTransport


def _normalize_sip_target(raw: str) -> str:
    """Normalize a phone number or SIP URI for ``CreateSIPParticipantRequest.sip_call_to``."""
    target = raw.strip()
    if not target:
        return ""
    if target.lower().startswith("tel:"):
        target = target[4:].strip()
    return target


@dataclass
class SipConfig:
    """Configuration for outbound SIP calling via a LiveKit SIP trunk."""

    uri: str = ""
    trunk_id: str | None = None
    call_timeout_s: float = 30.0
    url: str | None = None
    api_key: str | None = None
    api_secret: str | None = None
    room_prefix: str = "qsv-sip"
    identity_prefix: str = "qsv-caller"
    sip_participant_prefix: str = "qsv-sip-callee"
    agent_join_timeout_s: float = 20.0
    max_call_duration_s: int = 300
    play_dialtone: bool = False
    krisp_enabled: bool = False
    # Kept for backwards compatibility / future direct-SIP (PJSUA2) configs.
    username: str | None = None
    password: str | None = None
    codec: str = "PCMU"

    def resolved(self) -> SipConfig:
        """Resolve credentials from environment variables and validate required fields."""
        target = _normalize_sip_target(self.uri or os.environ.get("QSV_SIP_URI", ""))
        if not target:
            raise ValueError(
                "SIP transport needs a destination phone number or SIP URI: pass --sip-uri "
                "(e.g. '+14155550199' or 'sip:agent@example.com') or set QSV_SIP_URI."
            )
        if not math.isfinite(self.call_timeout_s) or self.call_timeout_s <= 0:
            raise ValueError(f"'call_timeout_s' must be > 0, got {self.call_timeout_s}")
        if not math.isfinite(self.agent_join_timeout_s) or self.agent_join_timeout_s <= 0:
            raise ValueError(f"'agent_join_timeout_s' must be > 0, got {self.agent_join_timeout_s}")

        url = self.url or os.environ.get("LIVEKIT_URL")
        key = self.api_key or os.environ.get("LIVEKIT_API_KEY")
        secret = self.api_secret or os.environ.get("LIVEKIT_API_SECRET")
        trunk = self.trunk_id or os.environ.get("LIVEKIT_SIP_TRUNK_ID")
        missing = [
            name
            for name, value in (
                ("LIVEKIT_URL", url),
                ("LIVEKIT_API_KEY", key),
                ("LIVEKIT_API_SECRET", secret),
                ("LIVEKIT_SIP_TRUNK_ID", trunk),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                "SIP transport needs "
                + ", ".join(missing)
                + " (set environment variables or pass --livekit-url / --sip-trunk-id)."
            )
        return SipConfig(
            uri=target,
            trunk_id=trunk,
            call_timeout_s=float(self.call_timeout_s),
            url=url,
            api_key=key,
            api_secret=secret,
            room_prefix=self.room_prefix,
            identity_prefix=self.identity_prefix,
            sip_participant_prefix=self.sip_participant_prefix,
            agent_join_timeout_s=float(self.agent_join_timeout_s),
            max_call_duration_s=int(self.max_call_duration_s),
            play_dialtone=self.play_dialtone,
            krisp_enabled=self.krisp_enabled,
            username=self.username,
            password=self.password,
            codec=self.codec,
        )


def _require_livekit_api():
    try:
        from livekit import api
    except ImportError as exc:
        raise ImportError(
            "The SIP transport needs livekit-api and livekit. "
            "Install them with `pip install voice-eval-toolkit[livekit]`."
        ) from exc
    return api


def _translate_sip_error(
    exc: Exception, *, target: str, trunk_id: str, timeout_s: float
) -> Exception:
    """Turn LiveKit/Twirp/SIP errors into concise, actionable exceptions."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return TimeoutError(
            f"SIP call to '{target}' was not answered within {timeout_s:g}s. "
            "Check that the destination is reachable, answers calls, and that trunk "
            f"'{trunk_id}' has outbound calling enabled."
        )

    metadata = getattr(exc, "metadata", None) or {}
    code_str = str(getattr(exc, "code", "") or "").lower()
    msg = str(getattr(exc, "message", None) or exc)

    sip_code = getattr(exc, "sip_status_code", None)
    if sip_code is None and "sip_status_code" in metadata:
        with contextlib.suppress(ValueError, TypeError):
            sip_code = int(metadata["sip_status_code"])
    sip_reason = getattr(exc, "sip_status", None) or metadata.get("sip_status") or ""
    status_label = f"SIP {sip_code} {sip_reason}".strip() if sip_code is not None else ""

    if code_str == "deadline_exceeded" or sip_code == 408:
        detail = f" ({status_label})" if status_label else ""
        return TimeoutError(
            f"SIP call to '{target}' timed out waiting for answer{detail} after {timeout_s:g}s."
        )
    if sip_code in (486, 600):
        return ConnectionRefusedError(
            f"SIP call to '{target}' was busy ({status_label}). "
            "Retry later or verify destination concurrency limits."
        )
    if sip_code in (403, 603, 608):
        return ConnectionRefusedError(
            f"SIP call to '{target}' was rejected ({status_label}). "
            f"Check outbound trunk '{trunk_id}' permissions, caller ID, and destination allowlists."
        )
    if sip_code in (404, 480, 484):
        return ConnectionError(
            f"SIP destination '{target}' is unreachable or invalid ({status_label}). "
            "Verify the E.164 phone number (e.g. +14155550199) or SIP URI."
        )
    if sip_code in (401, 407):
        return PermissionError(
            f"SIP trunk '{trunk_id}' authentication failed ({status_label}). "
            "Check the trunk username/password or IP ACL in LiveKit."
        )
    if sip_code is not None:
        return ConnectionError(f"SIP call to '{target}' failed ({status_label}): {msg}")

    if code_str in ("unauthenticated", "permission_denied"):
        return PermissionError(
            f"LiveKit SIP API rejected credentials ({code_str}): {msg}. "
            "Check LIVEKIT_API_KEY, LIVEKIT_API_SECRET, and SIP call permissions."
        )
    if code_str == "not_found":
        return ValueError(
            f"LiveKit SIP trunk '{trunk_id}' was not found: {msg}. "
            "Verify --sip-trunk-id or LIVEKIT_SIP_TRUNK_ID."
        )
    if code_str == "invalid_argument":
        return ValueError(
            f"Invalid SIP dial parameters for '{target}' on trunk '{trunk_id}': {msg}"
        )
    return ConnectionError(f"LiveKit SIP dial to '{target}' failed: {exc}")


class SipTransport(Transport):
    """Outbound SIP transport backed by LiveKit SIP + :class:`LiveKitTransport`."""

    name = "sip"
    realtime = True

    def __init__(
        self,
        config: SipConfig | None = None,
        *,
        api_factory: Callable[..., Any] | None = None,
        livekit_factory: Callable[[LiveKitConfig], LiveKitTransport] | None = None,
    ) -> None:
        super().__init__()
        self.config = config or SipConfig()
        self._api_factory = api_factory
        self._livekit_factory = livekit_factory or LiveKitTransport
        self._resolved: SipConfig | None = None
        self._lk: LiveKitTransport | None = None
        self._api: Any = None
        self._api_mod: Any = None
        self.room_name: str = ""
        self.sip_participant_identity: str = ""
        self.sip_call_id: str | None = None
        self._dialed: bool = False
        self._room_created: bool = False

    def _build_api_client(self, cfg: SipConfig) -> tuple[Any, Any]:
        api_mod = _require_livekit_api()
        factory = self._api_factory or api_mod.LiveKitAPI
        client = factory(url=cfg.url, api_key=cfg.api_key, api_secret=cfg.api_secret)
        return api_mod, client

    async def connect(self, ctx: CallContext) -> None:
        cfg = self.config.resolved()
        self._resolved = cfg
        api_mod, api_client = self._build_api_client(cfg)
        self._api_mod = api_mod
        self._api = api_client

        lk_cfg = LiveKitConfig(
            url=cfg.url,
            api_key=cfg.api_key,
            api_secret=cfg.api_secret,
            room_prefix=cfg.room_prefix,
            identity_prefix=cfg.identity_prefix,
            agent_join_timeout_s=cfg.agent_join_timeout_s,
        )
        lk = self._livekit_factory(lk_cfg)
        lk.transcripts = self.transcripts
        self._lk = lk

        self.sip_participant_identity = f"{cfg.sip_participant_prefix}-{ctx.call_id}"

        try:
            # Join the room and publish caller audio first so our audio subscriber is
            # already listening the instant the remote SIP callee answers.
            await lk._join_and_publish(ctx)
            self.room_name = lk.room_name
            self.live_lag_ms = lk.live_lag_ms
            self._room_created = True

            req = api_mod.CreateSIPParticipantRequest(
                sip_trunk_id=cfg.trunk_id,
                sip_call_to=cfg.uri,
                room_name=self.room_name,
                participant_identity=self.sip_participant_identity,
                participant_name="qsv-sip-agent",
                play_dialtone=cfg.play_dialtone,
                krisp_enabled=cfg.krisp_enabled,
                wait_until_answered=True,
            )
            ring_s = max(1, int(math.ceil(cfg.call_timeout_s)))
            if hasattr(req, "ringing_timeout"):
                req.ringing_timeout.seconds = ring_s
            if hasattr(req, "max_call_duration") and cfg.max_call_duration_s > 0:
                req.max_call_duration.seconds = int(cfg.max_call_duration_s)

            try:
                info = await asyncio.wait_for(
                    api_client.sip.create_sip_participant(req),
                    timeout=cfg.call_timeout_s + 5.0,
                )
            except Exception as exc:
                raise _translate_sip_error(
                    exc,
                    target=cfg.uri,
                    trunk_id=cfg.trunk_id or "",
                    timeout_s=cfg.call_timeout_s,
                ) from exc

            self._dialed = True
            self.sip_call_id = getattr(info, "sip_call_id", None) or None

            try:
                await lk._wait_for_agent_track(cfg.agent_join_timeout_s)
            except TimeoutError as exc:
                raise TimeoutError(
                    f"SIP call to '{cfg.uri}' was answered, but no remote audio track arrived in "
                    f"room '{self.room_name}' within {cfg.agent_join_timeout_s:g}s."
                ) from exc
        except Exception:
            await self.close()
            raise

    async def send_frame(self, frame: np.ndarray) -> None:
        if self._lk is None:
            raise RuntimeError("SIP transport is not connected")
        await self._lk.send_frame(frame)

    async def recv_frame(self) -> np.ndarray:
        if self._lk is None:
            raise RuntimeError("SIP transport is not connected")
        return await self._lk.recv_frame()

    def agent_recording(self) -> np.ndarray | None:
        if self._lk is None:
            return None
        return self._lk.agent_recording()

    async def close(self) -> None:
        """Hang up the SIP leg, delete the room, and close the WebRTC & API sessions."""
        lk = self._lk
        self._lk = None
        if lk is not None:
            with contextlib.suppress(Exception):
                await lk.close()

        api_client = self._api
        api_mod = self._api_mod
        room_name = self.room_name
        sip_identity = self.sip_participant_identity
        was_dialed = self._dialed
        room_created = self._room_created

        self._api = None
        self._dialed = False
        self._room_created = False

        if api_client is None:
            return

        try:
            if was_dialed and room_name and sip_identity and api_mod is not None:
                with contextlib.suppress(Exception):
                    await api_client.room.remove_participant(
                        api_mod.RoomParticipantIdentity(room=room_name, identity=sip_identity)
                    )
            if room_created and room_name and api_mod is not None:
                with contextlib.suppress(Exception):
                    await api_client.room.delete_room(
                        api_mod.DeleteRoomRequest(room=room_name)
                    )
        finally:
            with contextlib.suppress(Exception):
                await api_client.aclose()
