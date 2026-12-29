"""Store one CUDA return per SQLite row, including the bytes needed for recovery."""

import math
import os
import struct
import zlib


# Job index, full-precision affinity, input SHA-256, then three byte counts.
_HEADER = struct.Struct("<Id32sIII")
MAX_POSE_BYTES = 140000


def pack(entries):
    """Frame a group of individual PDBQTs for a single transaction."""
    if not 1 <= len(entries) <= 64:
        raise ValueError("Invalid checkpoint group size")
    parts = []
    for index, source, path, score, digest, pose in entries:
        if len(digest) != 32 or not math.isfinite(score) or not 0 < len(pose) <= MAX_POSE_BYTES:
            raise ValueError("Invalid checkpoint record")
        src = os.fspath(source).encode("utf-8", "surrogatepass")
        dst = os.fspath(path).encode("utf-8", "surrogatepass")
        parts.extend((_HEADER.pack(index, score, digest, len(src), len(dst), len(pose)),
                      src, dst, pose))
    data = b"".join(parts)
    return len(entries), zlib.crc32(data), data


def unpack(n, crc, data):
    """Check the whole row before returning any records to the recovery code."""
    if (not isinstance(n, int) or not 1 <= n <= 64 or not isinstance(data, bytes)
            or zlib.crc32(data) != crc):
        raise ValueError("Invalid checkpoint block or checksum")
    records = []
    offset = 0
    for _ in range(n):
        if offset + _HEADER.size > len(data):
            raise ValueError("Truncated checkpoint header")
        index, score, digest, s, p, size = _HEADER.unpack_from(data, offset)
        start = offset + _HEADER.size
        end = start + s + p
        offset = end + size
        if (not s or not p or not 0 < size <= MAX_POSE_BYTES or offset > len(data)
                or not math.isfinite(score)):
            raise ValueError("Invalid checkpoint record")
        source = data[start:start + s].decode("utf-8", "surrogatepass")
        path = data[start + s:end].decode("utf-8", "surrogatepass")
        records.append((index, source, path, score, digest, data[end:offset]))
    if offset != len(data):
        raise ValueError("Unexpected checkpoint suffix")
    return records


def groups(db):
    """Stream committed groups in order so resume can reconstruct writer rotation."""
    for row in db.execute("SELECT n, crc, data FROM blocks ORDER BY rowid"):
        yield unpack(*row)
