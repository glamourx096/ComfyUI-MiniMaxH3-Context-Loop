"""Project Asset Carousel sockets for still editing.

``MiniMaxH3ProjectAssetImages`` resolves Carousel picture tags into the IMAGE
sockets an edit or reference graph expects, so an asset never has to be
re-uploaded to be reachable. ``MiniMaxH3ProjectAssetPublish`` stores a rendered
still back into the same Run; it pauses the execution until the browser
confirms the tag, because that tag is what later prompts reference and a
published picture must never take over another card's tag.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
import uuid
from io import BytesIO
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from .chain_nodes import (
    PROJECT_ASSETS_TYPE,
    _await_review_decision,
    _output_root,
    _project_asset_store,
    _project_ownership_proof,
    _require_project_write,
    _strict_run_name,
)
from .project_assets import _TAG_RE, next_edit_tag, tag_owner
from .project_ownership import project_write_guard

try:
    from aiohttp import web
except ImportError:  # ComfyUI always ships aiohttp.
    web = None
try:
    from server import PromptServer
except ImportError:
    PromptServer = None


REFERENCE_IMAGE_SLOTS = 9
PAUSE_EVENT = "minimax_h3_project_asset_pause"
PAUSE_RESOLVED_EVENT = "minimax_h3_project_asset_pause_resolved"
_PAUSE_ROUTE = "/minimax_h3_context_loop/project-assets/publish"

_PUBLISH_PAUSES: dict[str, dict[str, Any]] = {}
_PUBLISH_LOCK = threading.Lock()


def _publish_event(event: str, payload: dict[str, Any]) -> None:
    if PromptServer is None or getattr(PromptServer, "instance", None) is None:
        return
    try:
        PromptServer.instance.send_sync(
            event, payload, PromptServer.instance.client_id)
    except Exception:  # A closed socket must not fail the publish itself.
        pass


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _project_asset_record(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("catalog"), dict):
        raise ValueError(
            "Connect the Project Asset Carousel's project_assets output.")
    return value


def _selected_tags(value: Any) -> list[str]:
    tags: list[str] = []
    for part in str(value or "").replace("\n", ",").split(","):
        tag = part.strip().lstrip("@#")
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def _available_picture_tags(catalog: dict[str, Any]) -> str:
    tags = [str(item.get("tag") or "") for item in catalog.get("assets", [])
            if bool(item.get("enabled", True))
            and str(item.get("kind") or "") == "image"
            and str(item.get("tag") or "")]
    return ", ".join(sorted(tags)) or "none"


def _enabled_picture(catalog: dict[str, Any], tag: str) -> dict[str, Any]:
    entry = tag_owner(catalog, tag)
    if entry is None:
        raise ValueError(
            "Project tag %r does not exist. Available picture tags: %s."
            % (tag, _available_picture_tags(catalog)))
    if not bool(entry.get("enabled", True)):
        raise ValueError(
            "Project tag %r is disabled in the Carousel. Enable it before "
            "using it as a picture." % tag)
    if str(entry.get("kind") or "") != "image":
        raise ValueError(
            "Project tag %r is a %s asset, not a picture."
            % (tag, str(entry.get("kind") or "unknown")))
    return entry


def _read_picture(path: str) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).unsqueeze(0)


def _encode_png(image: torch.Tensor) -> bytes:
    pixels = np.clip(image[0].cpu().numpy(), 0.0, 1.0) * 255.0
    buffer = BytesIO()
    Image.fromarray(pixels.round().astype(np.uint8)).save(
        buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _checked_tag(value: Any) -> str:
    """Return a confirmed tag, or '' when the caller left the field blank."""
    text = str(value or "").strip().lstrip("@#")
    if not text:
        return ""
    if _TAG_RE.fullmatch(text) is None:
        raise ValueError(
            "Tag %r is invalid: start with a letter and use only letters, "
            "numbers, _ or - (up to 64 characters)." % text)
    return text


def _source_asset(catalog: dict[str, Any], asset_id: Any) -> dict[str, Any] | None:
    wanted = str(asset_id or "").strip()
    if not wanted:
        return None
    entry = next((item for item in catalog.get("assets", [])
                  if str(item.get("id") or "") == wanted), None)
    if entry is None:
        # The source can disappear between the two nodes; the rendered picture
        # is still worth keeping, so publish it without a lineage parent.
        return None
    if str(entry.get("kind") or "") != "image":
        raise ValueError("A pipeline edit can only extend a picture asset.")
    return dict(entry)


def _tag_conflict(catalog: dict[str, Any], tag: str) -> dict[str, Any] | None:
    entry = tag_owner(catalog, tag)
    if entry is None:
        return None
    return {
        "id": str(entry.get("id") or ""),
        "tag": str(entry.get("tag") or ""),
        "enabled": bool(entry.get("enabled", True)),
        "original_name": str(entry.get("original_name") or ""),
    }


async def _pause_for_tag(payload: dict[str, Any]) -> dict[str, Any]:
    """Block one execution until the browser confirms or rejects the tag."""
    loop = asyncio.get_running_loop()
    request_id = uuid.uuid4().hex
    pause = dict(payload, request_id=request_id, loop=loop,
                 future=loop.create_future())
    with _PUBLISH_LOCK:
        _PUBLISH_PAUSES[request_id] = pause
    _publish_event(PAUSE_EVENT, _pause_public(pause))
    action = "interrupted"
    try:
        answer = await _await_review_decision(pause["future"], 0.0)
        action = str(answer.get("action") or "")
        return answer
    finally:
        with _PUBLISH_LOCK:
            _PUBLISH_PAUSES.pop(request_id, None)
        # ComfyUI's InterruptProcessingException derives from BaseException;
        # either way the closed panel is reported before the executor ends.
        _publish_event(PAUSE_RESOLVED_EVENT, {
            "request_id": request_id,
            "node_id": payload.get("node_id", ""),
            "action": action})


def _pause_public(pause: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in pause.items()
            if key not in ("loop", "future")}


def resolve_publish_pause(request_id: Any, answer: dict[str, Any]) -> bool:
    """Hand one browser decision to its waiting execution."""
    with _PUBLISH_LOCK:
        pause = _PUBLISH_PAUSES.get(str(request_id or ""))
    if pause is None:
        return False
    future = pause["future"]
    if future.done():
        return False
    try:
        pause["loop"].call_soon_threadsafe(
            lambda: None if future.done() else future.set_result(answer))
    except RuntimeError:
        return False
    return True


def pending_publish_pauses() -> list[dict[str, Any]]:
    with _PUBLISH_LOCK:
        pauses = list(_PUBLISH_PAUSES.values())
    return [_pause_public(pause) for pause in pauses]


class MiniMaxH3ProjectAssetImages:
    """Resolve Carousel picture tags into reference-ready IMAGE sockets."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project_assets": (PROJECT_ASSETS_TYPE, {
                    "tooltip": "Project assets from the Asset Carousel. The "
                               "Carousel stays the single source of media; "
                               "nothing is uploaded a second time."}),
                "tags": ("STRING", {
                    "default": "", "multiline": False,
                    "dynamicPrompts": False,
                    "tooltip": "Comma-separated picture tags in Picture "
                               "order: the first tag feeds image_1 and "
                               "<Picture 1>, the second image_2 and "
                               "<Picture 2>, and so on."}),
            },
        }

    RETURN_TYPES = ("IMAGE",) * REFERENCE_IMAGE_SLOTS + ("INT", "INT", "STRING")
    RETURN_NAMES = tuple(
        "image_%d" % (index + 1)
        for index in range(REFERENCE_IMAGE_SLOTS)) + (
            "width", "height", "asset_id")
    OUTPUT_TOOLTIPS = (
        *("Picture %d of the selected tags." % (index + 1)
          for index in range(REFERENCE_IMAGE_SLOTS)),
        "Width of the first selected picture, for editing at its own size.",
        "Height of the first selected picture.",
        "Asset id behind the first selected picture; connect to Publish to "
        "keep the edit in that asset's lineage.",
    )
    FUNCTION = "load"
    CATEGORY = "conditioning/minimax/context_loop/project"
    DESCRIPTION = (
        "Turn Carousel picture tags into IMAGE sockets. Select the tags once; "
        "every later edit only changes which assets those tags point at.")

    def load(self, project_assets, tags):
        store = _project_asset_store()
        record = _project_asset_record(project_assets)
        catalog = record["catalog"]
        selected = _selected_tags(tags)
        if not selected:
            raise ValueError("Select at least one picture tag.")
        if len(selected) > REFERENCE_IMAGE_SLOTS:
            raise ValueError(
                "This node exposes %d pictures; %d tags were selected."
                % (REFERENCE_IMAGE_SLOTS, len(selected)))
        entries = [_enabled_picture(catalog, tag) for tag in selected]
        images = [_read_picture(store.input_path(entry.get("input_path")))
                  for entry in entries]
        first = images[0]
        images.extend([None] * (REFERENCE_IMAGE_SLOTS - len(images)))
        return tuple(images) + (
            int(first.shape[2]), int(first.shape[1]),
            str(entries[0].get("id") or ""))


class MiniMaxH3ProjectAssetPublish:
    """Store a rendered still back into the Run, after confirming its tag."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project_assets": (PROJECT_ASSETS_TYPE, {
                    "tooltip": "Project assets from the Asset Carousel. Its "
                               "Run receives the picture, and this workflow "
                               "must be that project's owner while it writes."}),
                "images": ("IMAGE", {
                    "tooltip": "Rendered picture to store. A batch publishes "
                               "its first frame; keep the edit at one frame."}),
                "tag": ("STRING", {
                    "default": "", "multiline": False,
                    "dynamicPrompts": False,
                    "tooltip": "Tag proposed to the pause panel. Leave it "
                               "blank to propose <source>_edit_001. The tag "
                               "confirmed in the panel is what gets saved."}),
            },
            "optional": {
                "source_asset_id": ("STRING", {
                    "default": "", "multiline": False,
                    "dynamicPrompts": False,
                    "tooltip": "Asset this picture was edited from, normally "
                               "the Carousel Images asset_id. The published "
                               "picture joins that asset's lineage and reuses "
                               "its folder and reference options."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("status", "asset_id")
    OUTPUT_TOOLTIPS = (
        "What was published, reused, or rejected, plus the confirmed tag.",
        "Project asset id of the stored picture; blank when rejected.",
    )
    FUNCTION = "publish"
    OUTPUT_NODE = True
    CATEGORY = "conditioning/minimax/context_loop/project"
    DESCRIPTION = (
        "Store a rendered still as a new Carousel picture. Execution pauses "
        "until the tag is confirmed, so a picture is never saved under a tag "
        "another card already uses and no existing asset is overwritten.")

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        # Publishing is a side effect: a re-queued graph must publish again
        # instead of replaying a cached result.
        return float("NaN")

    async def publish(self, project_assets, images, tag="",
                      source_asset_id="", unique_id=None):
        record = _project_asset_record(project_assets)
        run_name = _strict_run_name(record.get("project"))
        store = _project_asset_store()
        # The Carousel fences its own writes and hands its live proof to every
        # consumer of project_assets, so this node writes under the same
        # workflow identity instead of claiming a second one.
        proof = _project_ownership_proof(record.get("_project_ownership"))
        if images is None or int(images.shape[0]) < 1:
            raise ValueError("Project Asset Publish needs a rendered picture.")
        notes: list[str] = []
        if int(images.shape[0]) > 1:
            notes.append("published frame 1 of %d"
                         % int(images.shape[0]))
        payload = _encode_png(images[:1])
        # Idempotent by picture, not by the tag the panel will confirm: a
        # re-queued graph must not add a second copy of the same still.
        operation_id = hashlib.sha256(payload).hexdigest()
        published = store.operation_asset(run_name, operation_id)
        if published is not None:
            asset = published["asset"]
            status = "already published @%s; no new asset" % asset.get("tag")
            return {"ui": {"text": [status]},
                    "result": (status, str(asset.get("id") or ""))}
        # Refuse before pausing: a read-only workflow cannot write at all.
        _require_project_write(run_name, proof, "publish a project asset")
        requested = ""
        widget_tag = str(tag or "")
        reason = ""
        while True:
            catalog = store.load(run_name)
            source = _source_asset(catalog, source_asset_id)
            if (source is None and str(source_asset_id or "").strip()
                    and not any(note.startswith("source asset")
                                for note in notes)):
                notes.append("source asset is gone; published without lineage")
            typed = ""
            try:
                typed = _checked_tag(requested or widget_tag)
            except ValueError as exc:
                requested, widget_tag, reason = "", "", str(exc)
            proposal = typed or next_edit_tag(
                catalog, (source or {}).get("tag"))
            conflict = _tag_conflict(catalog, proposal)
            if typed and conflict is not None:
                reason = (
                    "Tag %r is already used by %s. Choose a different tag."
                    % (typed, _card_label(conflict)))
            answer = await _pause_for_tag({
                "node_id": str(unique_id or ""),
                "run_name": run_name,
                "proposal": proposal,
                "conflict": conflict,
                "reason": reason,
                "notes": notes,
                "source": ({"id": str(source.get("id") or ""),
                            "tag": str(source.get("tag") or ""),
                            "original_name": str(
                                source.get("original_name") or "")}
                           if source else None),
                "server_now": time.time(),
            })
            if answer.get("action") == "reject":
                status = "rejected: nothing was published to %s" % run_name
                return {"ui": {"text": [status]}, "result": (status, "")}
            try:
                candidate = _checked_tag(answer.get("tag"))
            except ValueError as exc:
                requested, widget_tag, reason = "", "", str(exc)
                continue
            if not candidate:
                requested, widget_tag = "", ""
                reason = "Enter a tag before continuing."
                continue
            if _tag_conflict(store.load(run_name), candidate) is not None:
                requested, reason = candidate, (
                    "Tag %r was taken while this panel was open. Choose a "
                    "different tag." % candidate)
                continue
            requested = candidate
            break
        return self._store(run_name, store, proof, payload, operation_id,
                           requested, source_asset_id, notes)

    def _store(self, run_name, store, proof, payload, operation_id, tag,
               source_asset_id, notes):
        temporary = store.upload_path(run_name, "%s.png" % tag)
        try:
            with open(temporary, "wb") as handle:
                handle.write(payload)
            with project_write_guard(
                    _output_root(), run_name, proof,
                    "publish a project asset"):
                result = store.publish_pipeline_image(
                    run_name, temporary, tag=tag,
                    parent_asset_id=str(source_asset_id or "").strip(),
                    operation_id=operation_id)
        finally:
            _unlink(temporary)
        asset = result["asset"]
        status = "%s %s%s" % (
            "already published" if result.get("reused") else "published",
            "@" + str(asset.get("tag") or tag),
            " (%s)" % "; ".join(notes) if notes else "")
        return {"ui": {"text": [status]},
                "result": (status, str(asset.get("id") or ""))}


def _card_label(conflict: dict[str, Any]) -> str:
    state = "enabled" if conflict.get("enabled") else "disabled"
    name = conflict.get("original_name") or conflict.get("id", "")[:8]
    return "%s card (%s)" % (name, state)


def register_routes() -> None:
    if (PromptServer is None or web is None
            or getattr(PromptServer, "instance", None) is None):
        return

    async def pending(request):
        return web.json_response(
            {"items": pending_publish_pauses()},
            headers={"Cache-Control": "no-store"})

    async def continue_publish(request):
        try:
            body = await request.json()
            answer = {"action": "continue", "tag": str(body.get("tag") or "")}
            if not resolve_publish_pause(body.get("request_id"), answer):
                return web.json_response(
                    {"error": "This publish pause is no longer waiting."},
                    status=409)
            return web.json_response({"ok": True})
        except (TypeError, ValueError):
            return web.json_response(
                {"error": "The publish confirmation must be JSON."}, status=400)

    async def reject_publish(request):
        try:
            body = await request.json()
            if not resolve_publish_pause(
                    body.get("request_id"), {"action": "reject"}):
                return web.json_response(
                    {"error": "This publish pause is no longer waiting."},
                    status=409)
            return web.json_response({"ok": True})
        except (TypeError, ValueError):
            return web.json_response(
                {"error": "The publish rejection must be JSON."}, status=400)

    routes = PromptServer.instance.routes
    routes.get(_PAUSE_ROUTE + "/pending")(pending)
    routes.post(_PAUSE_ROUTE + "/continue")(continue_publish)
    routes.post(_PAUSE_ROUTE + "/reject")(reject_publish)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3ProjectAssetImages": MiniMaxH3ProjectAssetImages,
    "MiniMaxH3ProjectAssetPublish": MiniMaxH3ProjectAssetPublish,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3ProjectAssetImages": "Project Asset → Images",
    "MiniMaxH3ProjectAssetPublish": "Project Asset ← Image",
}

register_routes()
