"""Regression coverage for generated color/text clips across XML round trips."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from kdenlive_mcp.core.assets.model import MediaIndex
from kdenlive_mcp.core.timeline import ops
from kdenlive_mcp.core.timeline.model import Project, new_project
from kdenlive_mcp.kdenlive.adapter.xml_parser import KdenliveXmlParser
from kdenlive_mcp.kdenlive.adapter.xml_writer import KdenliveXmlWriter


def _props(element: ET.Element) -> dict[str, str]:
    return {
        name: (prop.text or "")
        for prop in element.findall("property")
        if (name := prop.get("name")) is not None
    }


def _generated_project() -> Project:
    project = new_project("Generated Clip Round Trip")
    sequence = project.active_sequence()
    assert sequence is not None
    video_one, video_two = sequence.video_tracks()
    ops.add_clip(
        project,
        sequence.id,
        video_one.id,
        position=0,
        in_point=0,
        out_point=90,
        clip_type="color",
        name="Custom Background",
        color="#ff0000",
    )
    ops.add_clip(
        project,
        sequence.id,
        video_two.id,
        position=0,
        in_point=0,
        out_point=120,
        clip_type="text",
        name="Custom Heading",
        text_content="Hello Kdenlive",
    )
    return project


def _assert_unique_ids_and_resolved_bin_refs(root: ET.Element) -> None:
    ids = [element.get("id") for element in root.iter() if element.get("id")]
    assert len(ids) == len(set(ids)), "MLT element IDs must be unique"

    main_bin = root.find("playlist[@id='main_bin']")
    assert main_bin is not None
    known_ids = set(ids)
    for entry in main_bin.findall("entry"):
        assert entry.get("producer") in known_ids, (
            f"main_bin references missing producer {entry.get('producer')!r}"
        )


def _generated_bin_producers(root: ET.Element) -> list[ET.Element]:
    elements_by_id = {
        element.get("id"): element for element in root.iter() if element.get("id")
    }
    main_bin = root.find("playlist[@id='main_bin']")
    assert main_bin is not None

    generated = []
    for entry in main_bin.findall("entry"):
        producer = elements_by_id[entry.get("producer")]
        if producer.tag != "producer":
            continue
        props = _props(producer)
        if (
            props.get("mlt_service") == "color"
            and props.get("kdenlive:playlistid") != "black_track"
        ):
            generated.append(producer)
    return generated


def _generated_bin_snapshot(root: ET.Element) -> list[tuple[str, str, str | None, str]]:
    snapshot = []
    for producer in _generated_bin_producers(root):
        props = _props(producer)
        text_filter = next(
            (
                filter_element
                for filter_element in producer.findall("filter")
                if _props(filter_element).get("mlt_service") == "dynamictext"
            ),
            None,
        )
        text = _props(text_filter).get("argument") if text_filter is not None else None
        snapshot.append(
            (
                props["kdenlive:clipname"],
                props["resource"],
                text,
                props["kdenlive:duration"],
            )
        )
    return sorted(snapshot)


def _write(project: Project) -> ET.Element:
    writer = KdenliveXmlWriter(project, MediaIndex(index_path=None))
    root = ET.fromstring(writer.to_string())
    _assert_unique_ids_and_resolved_bin_refs(root)
    return root


def test_repeated_writer_builds_drop_prior_generated_bin_references():
    project = _generated_project()
    writer = KdenliveXmlWriter(project, MediaIndex(index_path=None))

    first_root = ET.fromstring(writer.to_string())
    _assert_unique_ids_and_resolved_bin_refs(first_root)
    assert len(_generated_bin_producers(first_root)) == 2

    second_root = ET.fromstring(writer.to_string())
    _assert_unique_ids_and_resolved_bin_refs(second_root)
    assert len(_generated_bin_producers(second_root)) == 2


def test_generated_producer_duration_is_full_timeline_playtime():
    root = _write(_generated_project())

    durations = {
        _props(producer)["kdenlive:clipname"]: _props(producer)["kdenlive:duration"]
        for producer in _generated_bin_producers(root)
    }
    assert durations == {
        "Custom Background": "00:00:03.000",  # 90 frames at 30 fps
        "Custom Heading": "00:00:04.000",  # 120 frames at 30 fps
    }


def test_renamed_timeline_generated_clips_survive_parse_write_parse():
    original = _generated_project()
    first_root = _write(original)

    parsed_project, media_index = KdenliveXmlParser(
        ET.tostring(first_root, encoding="unicode")
    ).parse_project()
    parsed_clips = [
        clip
        for track in parsed_project.active_sequence().tracks
        for clip in track.clips
    ]
    assert sorted((clip.clip_type, clip.name) for clip in parsed_clips) == [
        ("color", "Custom Background"),
        ("text", "Custom Heading"),
    ]

    second_root = _write(parsed_project)
    reparsed_project, _ = KdenliveXmlParser(
        ET.tostring(second_root, encoding="unicode")
    ).parse_project()
    reparsed_clips = [
        clip
        for track in reparsed_project.active_sequence().tracks
        for clip in track.clips
    ]
    assert len(reparsed_clips) == 2
    assert sorted((clip.clip_type, clip.name) for clip in reparsed_clips) == [
        ("color", "Custom Background"),
        ("text", "Custom Heading"),
    ]


def test_bin_only_generated_clips_survive_repeated_parse_write_cycles():
    initial_root = _write(_generated_project())
    for playlist in initial_root.findall("playlist"):
        if playlist.get("id") == "main_bin":
            continue
        for child in list(playlist):
            playlist.remove(child)

    xml_text = ET.tostring(initial_root, encoding="unicode")
    expected = _generated_bin_snapshot(initial_root)
    assert len(expected) == 2

    for _ in range(2):
        project, media_index = KdenliveXmlParser(xml_text).parse_project()
        assert not [
            clip
            for sequence in project.sequences
            for track in sequence.tracks
            for clip in track.clips
        ], "bin-only clips must not be invented on the timeline"

        root = _write(project)
        assert _generated_bin_snapshot(root) == expected
        generated_ids = {
            producer.get("id") for producer in _generated_bin_producers(root)
        }
        timeline_entries = [
            entry
            for playlist in root.findall("playlist")
            if playlist.get("id") != "main_bin"
            for entry in playlist.findall("entry")
        ]
        assert not [
            entry for entry in timeline_entries if entry.get("producer") in generated_ids
        ], "preserving bin clips must not create timeline instances"
        xml_text = ET.tostring(root, encoding="unicode")
