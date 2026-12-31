"""Read trusted, locally mounted training images."""
from dataclasses import replace
from functools import lru_cache
import os
from pathlib import Path
import struct
import zipfile
import zlib
from skycua.native_protocol import EpisodeEvent, NativeAction
from skycua.unified_actions import UnifiedAction

DATA_ROOT = Path(os.environ.get("SKYCUA_DATA_DIR", "data"))
UB = DATA_ROOT / "train_raw/AgentNet-Ubuntu"
PREFIX = "agentnet://"
TARGET = {2: dict(desktop=27200, mobile=27200, web=27200, grounding=14400),
          3: dict(desktop=25600, mobile=12800, web=19200, grounding=6400)}

class AgentImages:
    """Read Info-ZIP split archives by disk-relative local header offsets.

    Only the central directory (on the final disk) and selected members are read.
    Handles ZIP64 member offsets, including large disk-relative offsets.
    """
    def __init__(self, folder):
        self.last = folder / "images.zip"
        self.parts = sorted(folder.glob("images.z[0-9][0-9]")) + [self.last]
        self.entries = {}
        if len(self.parts) == 1:
            return
        with self.last.open("rb") as f:
            f.seek(-98, 2)
            header = f.read(98)
            sig, disk, cd_disk, count, size, offset = struct.unpack_from("<4s12xII8xQQQ", header)
            if sig != b"PK\x06\x06" or disk != cd_disk or disk != len(self.parts)-1:
                raise ValueError("Expected complete AgentNet split ZIP64 volumes")
            f.seek(offset)
            directory = f.read(size)
        pos = 0
        for _ in range(count):
            fields = struct.unpack_from("<4s6H3I5H2I", directory, pos)
            if fields[0] != b"PK\x01\x02":
                raise ValueError("Bad central directory")
            n, extra, comment, volume = fields[10:14]
            pos += 46
            info = zipfile.ZipInfo(directory[pos:pos+n].decode())
            info.compress_type = fields[4]
            info.CRC, info.compress_size, info.file_size = fields[7:10]
            info.header_offset = fields[-1]
            info.extra = directory[pos+n:pos+n+extra]
            extra_data = info.extra
            while extra_data:
                tag, length = struct.unpack_from("<HH", extra_data)
                if tag == 1:
                    start = 4
                    for field in ("file_size", "compress_size", "header_offset"):
                        if getattr(info, field) == 0xffffffff:
                            setattr(info, field, struct.unpack_from("<Q", extra_data, start)[0])
                            start += 8
                extra_data = extra_data[4+length:]
            self.entries[info.filename] = volume, info
            pos += n + extra + comment

    def read(self, name):
        if len(self.parts) == 1:
            with zipfile.ZipFile(self.last) as archive:
                return archive.read(name)
        disk, info = self.entries[name]
        with self.parts[disk].open("rb") as f:
            f.seek(info.header_offset)
            head = f.read(30)
            n, extra = struct.unpack_from("<HH", head, 26)
            if head[:4] != b"PK\x03\x04" or f.read(n).decode() != name:
                raise ValueError(f"Wrong local header for {name}")
            f.seek(extra, 1)
            data = f.read(info.compress_size)
        while len(data) < info.compress_size:
            disk += 1
            with self.parts[disk].open("rb") as f:
                data += f.read(info.compress_size - len(data))
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            raise ValueError(f"Bad CRC for {name}")
        return data

@lru_cache(None)
def archive():
    return AgentImages(UB / "ubuntu_images")

@lru_cache(maxsize=256)
def media_archive(root, prefix):
    return zipfile.ZipFile(root / "media" / f"{prefix}.zip")


def image_bytes(path):
    if path.startswith("media://"):
        key = path.removeprefix("media://")
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid media digest")
        return media_archive(DATA_ROOT, key[:2]).read(key)
    if path.startswith(PREFIX):
        return archive().read(path[len(PREFIX):])
    return Path(path).read_bytes()


def episode_events(row):
    def restore_xml(op):
        return NativeAction(op["name"], op["kwargs"], tuple(map(restore_xml, op["actions"])))

    events = []
    for e in row["history"]:
        action = e["canonical_action"]
        if e["accepted_route"] == "native" and isinstance(action, dict) and "kwargs" in action:
            # Wave 3 XML snapshots include tools outside the legacy string grammar.
            events.append(EpisodeEvent(**dict(e, canonical_action=restore_xml(action),
                                             executed_operations=tuple(e["executed_operations"]))))
        elif e["accepted_route"] == "native" and isinstance(action, str):
            # Native-only desktop turns (e.g. open-loop sequences) have no
            # single fast target. project_history validates the serialized call.
            events.append(EpisodeEvent(**dict(e, executed_operations=tuple(e["executed_operations"]))))
        else:
            events.append(EpisodeEvent(**dict(e, canonical_action=UnifiedAction(**action),
                executed_operations=tuple(UnifiedAction(**a) for a in e["executed_operations"]))))
    return events

def compiler_inputs(row):
    """Materialize only the selected history images, keeping older action turns."""
    events = episode_events(row)
    n = len(row["image_paths"])-1
    hydrated = []
    for i, e in enumerate(events):
        if row.get("plan_handoff_stream") == "v3_self" and i > row["handoff_index"]:
            # Later self-sampled actions remain visible, but cannot replace the selected plan.
            e = replace(e, native_response_optional=None)
        before = None
        if i >= len(events)-n:
            # Packed manifests may have relocated just the selected frame list.
            before = image_bytes(row["image_paths"][i - (len(events) - n)])
        hydrated.append(replace(e, observation_before=before, observation_after=None))
    return dict(domain=row["domain"], task=row["instruction"], events=hydrated,
                history_images=n, current_image=image_bytes(row["image_path"]),
                episode_date=row.get("episode_date"), instruction_mode=row.get("instruction_mode"))

def bucket(row):
    return "grounding" if row["grounding"] else row["platform"]
