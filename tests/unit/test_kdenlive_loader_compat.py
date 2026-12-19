"""Writer regressions for Kdenlive's stricter GUI project loader.

``melt`` accepts XML that Kdenlive repairs or strips clips from. These tests
model the loader requirements observed in meltBuilder.cpp and real projects.
"""

from __future__ import annotations

import uuid
import xml.etree.ElementTree as ET

import pytest

from kdenlive_mcp.core.assets.model import MediaIndex
from kdenlive_mcp.core.timeline import ops
from kdenlive_mcp.core.timeline.model import new_project
from kdenlive_mcp.kdenlive.adapter.xml_writer import KdenliveXmlWriter


def _props(element: ET.Element) -> dict[str, str]:
    return {prop.get("name"): (prop.text or "") for prop in element.findall("property")}


@pytest.fixture()
def generated_project_xml(tmp_path) -> ET.Element:
    project = new_project("Loader Compatibility")
    sequence = project.active_sequence()
    video_one, video_two = sequence.video_tracks()
    ops.add_clip(
        project, sequence.id, video_one.id,
        position=0, in_point=0, out_point=90,
        clip_type="color", name="Red background", color="#ff0000",
    )
    ops.add_clip(
        project, sequence.id, video_two.id,
        position=0, in_point=0, out_point=90,
        clip_type="text", name="Greeting", text_content="Hello Kdenlive",
    )
    output = tmp_path / "generated.kdenlive"
    KdenliveXmlWriter(project, MediaIndex(index_path=None)).write(output)
    return ET.fromstring(output.read_text(encoding="utf-8"))


def test_top_level_mlt_ids_are_unique(generated_project_xml: ET.Element):
    ids = [element.get("id") for element in generated_project_xml if element.get("id")]
    assert len(ids) == len(set(ids)), "duplicate XML ids make Kdenlive resolve the wrong producer"


def test_generated_clips_have_bin_entries_and_valid_control_uuids(
    generated_project_xml: ET.Element,
):
    main_bin = generated_project_xml.find("playlist[@id='main_bin']")
    assert main_bin is not None
    generated = []
    for entry in main_bin.findall("entry"):
        producer = generated_project_xml.find(f"*[@id='{entry.get('producer')}']")
        if producer is None or producer.tag != "producer":
            continue
        props = _props(producer)
        if props.get("mlt_service") == "color" and props.get("kdenlive:playlistid") != "black_track":
            generated.append((producer, props))

    assert len(generated) == 2, "every generated color/text clip needs a main_bin entry"
    numeric_ids = set()
    for producer, props in generated:
        assert props["kdenlive:id"].isdigit()
        assert props["kdenlive:id"] not in numeric_ids
        numeric_ids.add(props["kdenlive:id"])
        control_uuid = uuid.UUID(props["kdenlive:control_uuid"])
        assert control_uuid.int != 0
        assert props["kdenlive:clipname"]


def test_builtin_track_compositions_are_marked_internal(generated_project_xml: ET.Element):
    sequence_tractor = list(generated_project_xml)[-2]
    transitions = sequence_tractor.findall("transition")
    assert transitions
    for transition in transitions:
        props = _props(transition)
        if props.get("always_active") == "1":
            assert props.get("internal_added") == "237", (
                "Kdenlive must skip user-composition validation for built-in track mixes"
            )


def test_active_sequence_is_registered_in_main_bin(generated_project_xml: ET.Element):
    sequence_tractor = list(generated_project_xml)[-2]
    main_bin = generated_project_xml.find("playlist[@id='main_bin']")
    assert main_bin is not None
    assert any(
        entry.get("producer") == sequence_tractor.get("id")
        for entry in main_bin.findall("entry")
    ), "the active sequence must be registered in main_bin or Kdenlive reports an unreferenced clip"

    props = _props(sequence_tractor)
    assert props["kdenlive:id"].isdigit()
    assert uuid.UUID(props["kdenlive:control_uuid"]).int != 0
    assert props["kdenlive:control_uuid"] == props["kdenlive:uuid"]
