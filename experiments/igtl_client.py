"""Read the engine's three OpenIGTLink v3 messages using only the Python standard library."""
import math
import socket
import struct
import time

HEADER = struct.Struct(">H12s20sQQQ")
EXTENDED = struct.Struct(">HHII")
IMAGE = struct.Struct(">H4B3H12f6H")
POINT = struct.Struct(">64s32s4B4f20s")
TYPES = (("IMAGE", "EndoscopeRGB"), ("TRANSFORM", "ProbeToRAS"), ("POINT", "PolypMemory"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _remainder(byte):
    value = byte << 56
    for _ in range(8):
        top = value >> 63
        value = (value << 1) & 0xffffffffffffffff
        if top:
            value ^= 0x42F0E1EBA9EA3693
    return value


_TABLE = tuple(map(_remainder, range(256)))


def crc64(data):
    value = 0
    table = _TABLE
    for byte in data:
        value = ((value & 0x00ffffffffffffff) << 8) ^ table[(value >> 56) ^ byte]
    return value


def connect(port):
    return socket.create_connection(("127.0.0.1", port), timeout=10)


def wait_clients(core, count):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        stats = core.health()
        if stats["igtl_connected_clients"] == count:
            return stats
        time.sleep(.005)
    raise TimeoutError(f"expected {count} IGTL subscribers")


def _read(sock, size):
    result = bytearray(size)
    view = memoryview(result)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("incomplete IGTL packet")
        view = view[n:]
    return result


def receive(sock):
    messages = []
    for _ in TYPES:
        header = HEADER.unpack(_read(sock, HEADER.size))
        require(14 <= header[4] <= 64 * 1024 * 1024, "unexpected body size")
        messages.append((header, _read(sock, header[4])))
    return messages


def _name(value):
    return value.rstrip(b"\0").decode("ascii")


def _metadata(body, start, index_size, size):
    count, = struct.unpack_from(">H", body, start)
    require(index_size == 2 + 8 * count, "v3 metadata index")
    pos = start + index_size
    fields = {}
    for i in range(count):
        k, encoding, n = struct.unpack_from(">HHI", body, start + 2 + 8 * i)
        require(k and n and encoding == 3 and pos + k + n <= len(body), "v3 metadata field")
        key = body[pos:pos+k].decode("ascii")
        require(key not in fields, "duplicate metadata key")
        fields[key] = body[pos+k:pos+k+n].decode("ascii")
        pos += k + n
    require(pos == start + index_size + size, "v3 metadata size")
    return fields


def decode(messages, frame, width=560, height=480, tools=None, metadata=None):
    require(len(messages) == 3, "missing message")
    payloads = []
    for (header, body), expected in zip(messages, TYPES):
        version, kind, device, timestamp, length, checksum = header
        require(version == 2 and (_name(kind), _name(device)) == expected, "general header")
        require(timestamp == messages[0][0][3] and timestamp >> 32 > 0, "timestamp")
        require(length == len(body) and checksum == crc64(body), "CRC64")
        ext, index_size, size, frame_id = EXTENDED.unpack_from(body)
        end = length - index_size - size
        require(ext == 12 and frame_id == frame and index_size >= 2 and end >= ext, "v3 extension")
        fields = _metadata(body, end, index_size, size)
        if expected[0] == "TRANSFORM":
            require(set(fields) == {"lumen_coverage_pct", "lumen_keyframes_count", "paris_class_code",
                                    "nice_class_code", "boundary_uncertainty_score", "contour_uncertainty_mm",
                                    "size_risk_tier", "odom_lcc_gain", "odom_radial_offset_mm",
                                    "odom_damped_steps"}, "P40 navigation metadata")
            if metadata is not None:
                metadata.update(fields)
        else:
            require(not fields, "unexpected metadata")
        payloads.append(memoryview(body)[ext:end])

    image, transform, points = payloads
    info = IMAGE.unpack_from(image)
    require(info[:8] == (1, 3, 3, 1, 1, width, height, 1), "IMAGE format")
    spacing = info[8]
    require(math.isfinite(spacing) and spacing > 0 and info[8:20] ==
            (spacing, 0, 0, 0, spacing, 0, 0, 0, 1, 0, 0, 0), "IMAGE geometry")
    rgb = image[IMAGE.size:]
    require(info[20:] == (0, 0, 0, width, height, 1) and len(rgb) == width * height * 3, "IMAGE data")

    values = struct.unpack(">12f", transform)
    matrix = tuple(values[row::3] for row in range(3)) + ((0., 0., 0., 1.),)
    require(all(map(math.isfinite, values)), "TRANSFORM non-finite")
    for i in range(3):
        for j in range(3):
            product = sum(matrix[i][k] * matrix[j][k] for k in range(3))
            require(abs(product - int(i == j)) < 1e-5, "TRANSFORM orthonormality")
    a, b, c, _ = matrix
    det = sum(a[i] * (b[(i+1) % 3] * c[(i+2) % 3] - b[(i+2) % 3] * c[(i+1) % 3]) for i in range(3))
    require(abs(det - 1) < 1e-5, "TRANSFORM handedness")

    landmarks = {}
    for name, group, r, g, b, alpha, x, y, z, radius, owner in POINT.iter_unpack(points):
        if _name(name) == "ToolTip":
            prefix, state, distance = _name(group).split("/")
            require(prefix == "Tool" and state in ("Live", "Frozen") and distance.endswith("mm"), "tool state")
            mm = None if distance == "NAmm" else float(distance[:-2])
            require(mm is None or (math.isfinite(mm) and mm >= 0), "tool distance")
            require(not _name(owner) and radius == 0 and all(map(math.isfinite, (x, y, z))) and
                    (r, g, b, alpha) == (255, 151, 85, 255), "tool POINT")
            if tools is not None:
                tools.append(((x, y, z), state == "Frozen", mm))
            continue
        ghost = _name(group) == "Ghost"
        require(_name(group) in ("Ghost", "Locked") and not _name(owner), "POINT group")
        require((r, g, b, alpha) == ((255, 191, 96, 255) if ghost else (49, 222, 197, 255)), "POINT color")
        label, uid = _name(name).split("-")
        require(label == ("Ghost" if ghost else "Lock") and int(uid) > 0 and int(uid) not in landmarks, "POINT ID")
        require(all(map(math.isfinite, (x, y, z, radius))) and radius >= 0, "POINT geometry")
        landmarks[int(uid)] = (ghost, (x, y, z))
    return rgb, spacing, matrix, landmarks


def verify_landmarks(matrix, spacing, landmarks, observed, ghosts, previous):
    require(set(landmarks) == set(observed) | set(ghosts), "POINT membership")
    for uid, (ghost, position) in landmarks.items():
        require(ghost == (uid in ghosts), "POINT state")
        if ghost:
            require(previous.get(uid) == position, "ghost moved since last observation")
            continue
        x, y = observed[uid]
        local = (x * spacing, y * spacing, 0, 1)
        for row, actual in zip(matrix, position):
            require(abs(sum(a * b for a, b in zip(row, local)) - actual) < 1e-4, "POINT projection")
        previous[uid] = position
