#!/usr/bin/env python3
"""Geiru Keystone: clean anchor graft, post-sampling restore, drift exemption."""

import importlib
import importlib.util
import json
import math
import pathlib
import sys
import tempfile
import types

import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = "h3_geiru_keystone_unit"
TEST_OUTPUT = tempfile.TemporaryDirectory(prefix="h3-keystone-test-")

# --- comfy stubs -----------------------------------------------------------
comfy = types.ModuleType("comfy")
comfy.__path__ = []
patcher = types.ModuleType("comfy.patcher_extension")


class WrappersMP:
    OUTER_SAMPLE = "outer_sample"


patcher.WrappersMP = WrappersMP
utils = types.ModuleType("comfy.utils")


def pack_latents(latents):
    shapes = [tensor.shape for tensor in latents]
    packed = torch.cat([tensor.reshape(tensor.shape[0], 1, -1)
                        for tensor in latents], dim=-1)
    return packed, shapes


def unpack_latents(combined, shapes):
    parts = []
    for shape in shapes:
        cut = math.prod(shape[1:])
        piece = combined[:, :, :cut]
        combined = combined[:, :, cut:]
        parts.append(piece.reshape([piece.shape[0]] + list(shape)[1:]))
    return parts


utils.pack_latents = pack_latents
utils.unpack_latents = unpack_latents
comfy.patcher_extension = patcher
comfy.utils = utils
sys.modules.update({
    "comfy": comfy,
    "comfy.patcher_extension": patcher,
    "comfy.utils": utils,
})

folder_paths = types.ModuleType("folder_paths")
folder_paths.get_output_directory = lambda: TEST_OUTPUT.name
folder_paths.get_temp_directory = lambda: TEST_OUTPUT.name
folder_paths.get_input_directory = lambda: str(ROOT)
folder_paths.get_annotated_filepath = lambda value: str(value)
sys.modules["folder_paths"] = folder_paths

package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
nodes = types.ModuleType(PACKAGE + ".nodes")
nodes.MiniMaxH3MotionContext = object
nodes._claim_inline_patch_ownership = lambda _conditioning=None: "test"
nodes._prepare_native_guide_conditioning = lambda value: value
nodes._resize = lambda *args: None
nodes._streams_from_latent = lambda *args: None
sys.modules[nodes.__name__] = nodes

spec = importlib.util.spec_from_file_location(
    PACKAGE + ".chain_nodes", ROOT / "chain_nodes.py")
chain = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = chain
spec.loader.exec_module(chain)

contracts = importlib.import_module(PACKAGE + ".contracts_v05")
keystone = importlib.import_module(PACKAGE + ".geiru_keystone")
drift = importlib.import_module(PACKAGE + ".drift_control")


# --- the preset keeps Hard picture's frame counts --------------------------
anchor_preset = contracts.transition_policy("geiru_keystone_av")
hard = contracts.transition_policy("hard_av")
assert anchor_preset["continuation_mode"] == hard["continuation_mode"]
assert anchor_preset["context_length"] == hard["context_length"]
assert anchor_preset["keystone"]["version"] == (
    contracts.GEIRU_KEYSTONE_RECIPE["version"])
assert anchor_preset["keystone"]["source"] == "shot_start"
# Every plan authored before this feature must hash exactly as it did: no
# keystone key may appear on a preset that predates it.
assert "keystone" not in hard, hard
assert contracts.GENERATION_SCENE_PROFILES["Geiru Keystone"] == "geiru_keystone_av"
assert "geiru_keystone_av" in contracts.PRIMARY_TRANSITION_PRESETS
assert "geiru_keystone_av" in contracts.ADVANCED_TRANSITION_PRESETS
# Resolved presets are isolated copies: one plan cannot edit another's recipe.
first = contracts.transition_preset("geiru_keystone_av")
first["keystone"]["row"] = 3
assert contracts.transition_preset("geiru_keystone_av")["keystone"]["row"] == 0
print("contract: Geiru Keystone keeps Hard picture's 39-frame boundary pass")


# --- the graft ------------------------------------------------------------
video = torch.arange(1 * 4 * 3 * 2 * 2, dtype=torch.float32).reshape(1, 4, 3, 2, 2)
mask = torch.ones_like(video)
anchor = torch.full((1, 4, 5, 2, 2), -7.0)
chain_row = video[:, :, 0:1].clone()
before_graft = video.clone()
original = keystone.graft(video, mask, anchor)
assert torch.equal(original, chain_row)
assert torch.equal(video[:, :, 0:1], anchor[:, :, :1])
assert float(mask[:, :, 0:1].max()) == 0.0
assert float(mask[:, :, 1:].min()) == 1.0

for bad in (torch.zeros((1, 4, 1, 3, 2)), torch.zeros(4)):
    try:
        keystone.graft(video.clone(), mask.clone(), bad)
    except ValueError as exc:
        assert "doesn't match this scene" in str(exc) or "video latent" in str(exc)
    else:
        raise AssertionError("Geiru Keystone accepted a mismatched anchor")
print("graft: latent 0 locked to the anchor, original row kept for restore pass")


# --- the restore ----------------------------------------------------------
audio = torch.full((1, 2, 1, 6), 5.0)
packed, shapes = pack_latents([video.clone(), audio])
restore = keystone._restore(original)
out = restore(lambda *args, **kwargs: packed, None, None, None, None,
              None, None, None, None, latent_shapes=shapes)
parts = unpack_latents(out, shapes)
assert torch.equal(parts[0][:, :, 0:1], chain_row)
assert torch.equal(parts[0][:, :, 1:], before_graft[:, :, 1:])
assert torch.equal(parts[1], audio)
print("restore: the chain's own latent 0 is put back, video+audio stay packed")


# --- Drift-Control AV leaves the anchor row alone -------------------------
shape = (1, 24, 72, 46, 36)
packed_mask = torch.ones((1, 1, shape[1] * shape[2] * shape[3] * shape[4]))
_, plain = drift.apply_dynamic_prefix_mask(packed_mask, shape, 12, 1.0, 4)
_, locked = drift.apply_dynamic_prefix_mask(
    packed_mask, shape, 12, 1.0, 4, locked_rows=(0,))
plain_rows = plain.reshape(shape[2], shape[3], shape[4])
locked_rows = locked.reshape(shape[2], shape[3], shape[4])
assert float(plain_rows[0].min()) > 0.9
assert float(locked_rows[0].max()) == 0.0
assert torch.equal(plain_rows[1:12], locked_rows[1:12])
assert torch.equal(plain_rows[12:], locked_rows[12:])
print("drift: the matched-noise ramp skips the locked anchor row pass")


# --- plan wiring ----------------------------------------------------------
def plan_for(preset, cut_scenes=()):
    shots = []
    for index in range(1, 5):
        shot = {"id": "s%d" % index, "prompt": "shot %d" % index, "length": 90}
        if index in cut_scenes:
            # An independent scene: guide mode with no carried picture.
            shot["continuation_mode"] = "guide"
            shot["context_length"] = 0
        shots.append(shot)
    policy = contracts.chain_policy(preset, "generated", "off", "on", False)
    return chain._normalize_plan(
        json.dumps({"shots": shots}), "keystone-test", 576, 736, 39, "video",
        "head", "disabled", "generated_audio", 39, 10.0, 8, 11, 18, "", 0,
        "masked_av", policy)


anchor_plan = plan_for("geiru_keystone_av")
assert chain._geiru_keystone_recipe(anchor_plan, 2)["version"] == (
    contracts.GEIRU_KEYSTONE_RECIPE["version"])
assert chain._geiru_keystone_recipe(plan_for("hard_av"), 2) is None
# A linear chain starts at scene 1; a visual cut restarts the shot where it
# happened, so the anchor follows the picture the scene actually continues.
assert chain._geiru_keystone_source_scene(anchor_plan, 4) == 1
assert chain._geiru_keystone_source_scene(
    plan_for("geiru_keystone_av", cut_scenes=(3,)), 4) == 3
# A scene that starts its own shot has nothing to graft: its frame 0 is clean.
assert chain._geiru_keystone_anchor({}, anchor_plan, 1) is None
# Requested but unavailable is a hard error, not a silent downgrade.
try:
    chain._geiru_keystone_anchor({}, anchor_plan, 4)
except ValueError as exc:
    assert "scene 1" in str(exc) and "checkpoint" in str(exc)
else:
    raise AssertionError("Geiru Keystone continued without its anchor scene")

# The recipe is part of the saved scene dependency, next to the other borrowed
# boundary recipes, so a different anchor cannot be resumed as if it matched.
record = chain._scene_dependency_record(anchor_plan, 2)
assert record["scopes"]["incoming_boundary"]["geiru_keystone_recipe"] == (
    chain._geiru_keystone_recipe(anchor_plan, 2))
assert "geiru_keystone_recipe" not in (
    chain._scene_dependency_record(plan_for("hard_av"), 2)
)["scopes"]["incoming_boundary"]
print("plan: shot-start anchor resolution, hard error, dependency record pass")


# --- per-scene clean anchor -----------------------------------------------
def scene_plan(preset, keystone_overrides):
    shots = []
    for index in range(1, 5):
        shot = {"id": "s%d" % index, "prompt": "shot %d" % index,
                "length": 90}
        if index in keystone_overrides:
            shot["keystone"] = keystone_overrides[index]
        shots.append(shot)
    policy = contracts.chain_policy(preset, "generated", "off", "on", False)
    return chain._normalize_plan(
        json.dumps({"shots": shots}), "keystone-test", 576, 736, 39, "video",
        "head", "disabled", "generated_audio", 39, 10.0, 8, 11, 18, "", 0,
        "masked_av", policy)


# A scene turns the anchor on over a plain Hard AV plan, without touching the
# preset every other scene inherits.
scene_anchor = scene_plan("hard_av", {3: True})
assert scene_anchor["shots"][2]["keystone"] is True
assert "keystone" not in scene_anchor["shots"][1]
assert chain._geiru_keystone_recipe(scene_anchor, 2) is None
assert chain._geiru_keystone_recipe(scene_anchor, 3) == (
    contracts.GEIRU_KEYSTONE_RECIPE)
assert "geiru_keystone_recipe" in chain._scene_dependency_record(
    scene_anchor, 3)["scopes"]["incoming_boundary"]
assert "geiru_keystone_recipe" not in chain._scene_dependency_record(
    scene_anchor, 2)["scopes"]["incoming_boundary"]

# An explicit off wins over the Plan profile; absence still inherits it.
mixed_anchor = scene_plan("geiru_keystone_av", {2: False})
assert chain._geiru_keystone_recipe(mixed_anchor, 2) is None
assert chain._geiru_keystone_recipe(mixed_anchor, 3) == (
    contracts.GEIRU_KEYSTONE_RECIPE)
assert chain._geiru_keystone_recipe(anchor_plan, 2) == (
    contracts.GEIRU_KEYSTONE_RECIPE)
# The override is a scene declaration, so it invalidates only that scene and
# the continuations after it.
assert chain._scene_dependency_record(
    scene_anchor, 2)["generation_hash"] == chain._scene_dependency_record(
    plan_for("hard_av"), 2)["generation_hash"]
assert chain._scene_dependency_record(
    scene_anchor, 3)["generation_hash"] != chain._scene_dependency_record(
    plan_for("hard_av"), 3)["generation_hash"]
for invalid in ("maybe", 2, [], {}):
    try:
        scene_plan("hard_av", {2: invalid})
    except ValueError as exc:
        assert "keystone override" in str(exc)
    else:
        raise AssertionError("a Plan accepted keystone %r" % (invalid,))
print("plan: per-scene clean anchor, inherit/off overrides, dependency pass")
