#!/usr/bin/env python3
"""Project asset pipeline publishing: edit tags, lineage, and reuse."""

import pathlib
import sys
import tempfile
import wave

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project_assets import (  # noqa: E402
    ProjectAssetStore, next_edit_tag, tag_owner,
)


def _catalog(*tags, enabled=True):
    return {"assets": [
        {"id": "asset_%d" % index, "tag": tag, "kind": "image",
         "enabled": enabled, "updated_at": "2026-01-0%dT00:00:00Z" % (index + 1)}
        for index, tag in enumerate(tags)]}


def check_tags():
    assert next_edit_tag({"assets": []}) == "edit_001"
    assert next_edit_tag({"assets": []}, "frame1") == "frame1_edit_001"
    assert next_edit_tag(_catalog("frame1_edit_001", "frame1_edit_007",
                                  "frame2_edit_003"), "frame1") == "frame1_edit_008"
    # Counters are per source tag; an unrelated edit never pushes the number.
    assert next_edit_tag(_catalog("edit_003", "frame1_edit_009")) == "edit_004"
    # A long source tag still leaves room for the three-digit ordinal.
    long_tag = next_edit_tag({"assets": []}, "x" * 90)
    assert len(long_tag) <= 64 and long_tag.endswith("_edit_001")
    # The @-prefix a prompt uses is not part of the stored tag.
    assert next_edit_tag({"assets": []}, "@hero") == "hero_edit_001"

    # Enabled cards win a shared tag, and disabled cards are still owners.
    catalog = {"assets": [
        {"id": "old", "tag": "frame1", "enabled": False,
         "updated_at": "2026-02-01T00:00:00Z"},
        {"id": "live", "tag": "frame1", "enabled": True,
         "updated_at": "2026-01-01T00:00:00Z"},
    ]}
    assert tag_owner(catalog, "frame1")["id"] == "live"
    assert tag_owner(_catalog("solo", enabled=False), "solo")["id"] == "asset_0"
    assert tag_owner(catalog, "frame2") is None
    assert tag_owner(catalog, "") is None


def check_publish(root):
    input_root = root / "input"
    output_root = root / "output"
    source = input_root / "hero.png"
    source.parent.mkdir(parents=True)
    Image.new("RGB", (64, 48), (120, 80, 40)).save(source)
    rendered = root / "rendered.png"
    Image.new("RGB", (64, 48), (30, 160, 90)).save(rendered)
    store = ProjectAssetStore(str(input_root), str(output_root))
    original = store.import_file("gym3", source, role="picture", tag="frame1")
    original_id = original["asset"]["id"]
    store.update("gym3", original_id, {"options": {"timeline_mode": "sequential"}})
    folder = store.create_folder("gym3", "Edits")["folder"]["id"]
    store.update("gym3", original_id, {"folder_id": folder})
    original_bytes = pathlib.Path(store.asset("gym3", original_id)[1]).read_bytes()

    first = store.publish_pipeline_image(
        "gym3", rendered, tag="frame1_edit_001",
        parent_asset_id=original_id, operation_id="op-1")
    asset = first["asset"]
    assert asset["tag"] == "frame1_edit_001"
    assert asset["parent_asset_id"] == original_id
    assert asset["transform"] == {"kind": "pipeline_edit", "operation_id": "op-1"}
    assert asset["role"] == "picture" and asset["enabled"] is True
    assert asset["source_kind"] == "pipeline"
    assert asset["original_name"] == "frame1_edit_001.png"
    # A pipeline edit inherits its source's reference options and folder so it
    # stays in that card's lineage tree.
    assert asset["options"] == {"timeline_mode": "sequential"}
    assert asset["folder_id"] == folder
    # The source keeps its media, tag, and availability: nothing is overwritten.
    assert pathlib.Path(store.asset("gym3", original_id)[1]).read_bytes() == original_bytes
    assert tag_owner(store.load("gym3"), "frame1")["id"] == original_id

    # Retried executions reuse the published asset instead of adding a copy.
    again = store.publish_pipeline_image(
        "gym3", rendered, tag="frame1_edit_001",
        parent_asset_id=original_id, operation_id="op-1")
    assert again["reused"] is True and again["asset"]["id"] == asset["id"]
    assert len(store.load("gym3")["assets"]) == 2

    # A taken tag is an error, never a silent "@frame1_2" rename.
    try:
        store.publish_pipeline_image(
            "gym3", rendered, tag="frame1_edit_001",
            parent_asset_id=original_id, operation_id="op-2")
    except ValueError as exc:
        assert "already used" in str(exc), exc
    else:
        raise AssertionError("A duplicate tag must be rejected.")
    assert [item["tag"] for item in store.load("gym3")["assets"]].count(
        "frame1_edit_001") == 1

    # No source connected: a plain card at the catalog root.
    standalone = store.publish_pipeline_image(
        "gym3", rendered, tag="edit_001", operation_id="op-3")["asset"]
    assert standalone["parent_asset_id"] == ""
    assert standalone["tag"] == "edit_001"

    # Every published picture is mirrored with the Run's recovery copy.
    mirror = (output_root / "h3_chains" / "gym3" / "assets"
              / asset["relative_path"])
    assert mirror.is_file(), mirror
    # And it is an ordinary ComfyUI input file, so core loaders can open it.
    shared = input_root / "h3_projects" / "gym3" / asset["relative_path"]
    assert shared.is_file(), shared
    # Only pictures can adopt an image edit; sound never can.
    clip = root / "voice.wav"
    with wave.open(str(clip), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x00\x00" * 480)
    audio = store.import_file(
        "gym3", clip, role="audio_reference", tag="voice")
    try:
        store.publish_pipeline_image(
            "gym3", rendered, tag="voice_edit_001",
            parent_asset_id=audio["asset"]["id"], operation_id="op-4")
    except ValueError as exc:
        assert "image" in str(exc), exc
    else:
        raise AssertionError("Only pictures can be extended by a still edit.")


def main():
    check_tags()
    with tempfile.TemporaryDirectory() as temporary:
        check_publish(pathlib.Path(temporary))
    print("H3 Project Asset Publish: edit tags, lineage, mirror, and reuse pass")


if __name__ == "__main__":
    main()
