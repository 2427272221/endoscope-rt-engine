"""Strict reader for the project's explicit-length DICOM SR and FHIR R4 export profiles.

This is a regression oracle for the emitted subset, not a general DICOM/FHIR validator.
"""
import math
import re
import struct


SOP = "1.2.840.10008.5.1.4.1.1.88.33"
TRANSFER = "1.2.840.10008.1.2.1"
METRICS = {
    "lesion-area": ("42798000", "SCT", "mm2", "lesion_area_mm2"),
    "lesion-diameter": ("81827009", "SCT", "mm", "lesion_diameter_mm"),
    "lesion-irregularity": ("IRREGULARITY", "99RT", "1", "lesion_irregularity_index"),
}
VDI = "vascular-density-index"
EVENT_METRICS = {
    "unique-lesion-count": ("UNIQUE", "99RT", "1", "unique_lesion_count"),
    "reid-recall-count": ("REID", "99RT", "1", "reid_recall_count"),
    "bbps-score": ("BBPS-PROXY", "99RT", "1", "bbps_score"),
}
OPTICS_METRICS = {
    "lumen-center-x": ("LUMEN-X", "99RT", "1", "lumen_center_x"),
    "lumen-center-y": ("LUMEN-Y", "99RT", "1", "lumen_center_y"),
    "lumen-confidence": ("LUMEN-CONF", "99RT", "1", "lumen_confidence"),
    "optics-comp-ms": ("OPTICS-MS", "99RT", "ms", "optics_comp_ms"),
}
PHASES = ("ADVANCEMENT", "WITHDRAWAL_INSPECTION", "CLOSEUP_VASCULAR", "MUCOSAL_WASH", "INTERVENTION")
WORKFLOW_METRICS = {
    "workflow-phase": ("PHASE", "99RT", "1", "workflow_phase"),
    "effective-withdrawal-sec": ("WITHDRAWAL", "99RT", "s", "effective_withdrawal_sec"),
    "autodoc-captured-count": ("AUTODOC", "99RT", "1", "autodoc_captured_count"),
}
TOOL_METRICS = {
    "tool-present": ("TOOL-PRESENT", "99RT", "1", "tool_present"),
    "tool-interaction-active": ("TOOL-FROZEN", "99RT", "1", "tool_interaction_active"),
    "tool-tip-x": ("TOOL-X", "99RT", "1", "tool_tip_x"),
    "tool-tip-y": ("TOOL-Y", "99RT", "1", "tool_tip_y"),
    "tool-lesion-distance-mm": ("TOOL-DIST", "99RT", "mm", "tool_lesion_distance_mm"),
}
MOSAIC_METRICS = {
    "lumen-coverage-pct": ("LUMEN-COVERAGE", "99RT", "%", "lumen_coverage_pct"),
    "lumen-keyframes-count": ("LUMEN-KEYFRAMES", "99RT", "1", "lumen_keyframes_count"),
    "paris-class-code": ("PARIS-CLASS", "99RT", "1", "paris_class_code"),
    "nice-class-code": ("NICE-CLASS", "99RT", "1", "nice_class_code"),
}
SPECULAR_METRICS = {
    "specular-restore-active": ("SPEC-ACTIVE", "99RT", "1", "specular_restore_active"),
    "specular-restored-pixels": ("SPEC-PIXELS", "99RT", "1", "specular_restored_pixels"),
    "specular-restore-ms": ("SPEC-MS", "99RT", "ms", "specular_restore_ms"),
}
BOUNDARY_METRICS = {
    "boundary-uncertainty-score": ("BND-SCORE", "99RT", "1", "boundary_uncertainty_score"),
    "contour-uncertainty-mm": ("BND-HALF", "99RT", "mm", "contour_uncertainty_mm"),
    "size-risk-tier": ("SIZE-TIER", "99RT", "1", "size_risk_tier"),
}
EXPORT_METRICS = {**BOUNDARY_METRICS, **SPECULAR_METRICS, **MOSAIC_METRICS, **TOOL_METRICS, **WORKFLOW_METRICS, **OPTICS_METRICS, **METRICS, VDI: ("VDI", "99RT", "1", "vascular_density_index"), **EVENT_METRICS}
UID = re.compile(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*))+")
DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")
SHORT = {"CS", "DA", "DS", "IS", "LO", "PN", "SH", "TM", "UI", "UL"}
LONG = {"OB", "SQ", "UT"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _dataset(raw, pos, end, depth=0):
    """仅接受本项目写出的显式长度小端编码，每一层必须恰好耗尽。"""
    require(depth <= 12, "SQ nesting too deep")
    fields = {}
    previous = -1
    while pos < end:
        require(pos + 8 <= end, "truncated tag")
        group, element, code, length = struct.unpack_from("<HH2sH", raw, pos)
        tag = group << 16 | element
        vr = code.decode("ascii")
        require(previous < tag and vr in SHORT | LONG, f"tag order/VR {tag:08x}")
        previous = tag
        pos += 8
        if vr in LONG:
            require(length == 0 and pos + 4 <= end, "reserved bytes or long VR header")
            length, = struct.unpack_from("<I", raw, pos)
            pos += 4
        stop = pos + length
        require(not length % 2 and stop <= end, f"value length {tag:08x}")
        if vr == "SQ":
            value = []
            while pos < stop:
                require(pos + 8 <= stop, "truncated SQ item")
                g, e, size = struct.unpack_from("<HHI", raw, pos)
                pos += 8
                require((g, e) == (0xfffe, 0xe000) and not size % 2 and pos + size <= stop, "item boundary")
                value.append(_dataset(raw, pos, pos + size, depth + 1))
                pos += size
        elif vr == "UL":
            require(length == 4, "UL length")
            value, = struct.unpack_from("<I", raw, pos)
        elif vr == "OB":
            value = raw[pos:stop]
        elif vr == "UI":
            value = raw[pos:stop].removesuffix(b"\0").decode("ascii")
            require(length <= 64 and UID.fullmatch(value), "invalid UID or padding")
        else:
            value = raw[pos:stop].removesuffix(b" ").decode("utf-8")
            require("\0" not in value and not value.endswith(" "), "text padding")
            if vr == "DS":
                require(length <= 16 and DECIMAL.fullmatch(value) and math.isfinite(float(value)), "DS")
        fields[tag] = (vr, value)
        pos = stop
    return fields


def _get(fields, tag, vr):
    require(tag in fields and fields[tag][0] == vr, f"expected {tag:08x} {vr}")
    return fields[tag][1]


def _one(fields, tag):
    items = _get(fields, tag, "SQ")
    require(len(items) == 1, f"expected one item {tag:08x}")
    return items[0]


def _code(fields, tag=0x0040a043):
    item = _one(fields, tag)
    require(_get(item, 0x00080104, "LO"), "missing meaning")
    return _get(item, 0x00080100, "SH"), _get(item, 0x00080102, "SH")


def _template(fields, number):
    template = _one(fields, 0x0040a504)
    require(_get(template, 0x00080105, "CS") == "DCMR" and
            _get(template, 0x0040db00, "CS") == number, "template")


def _content(fields, code, kind, relation="CONTAINS"):
    require(_code(fields) == code and _get(fields, 0x0040a040, "CS") == kind, f"content {code}")
    if kind == "CONTAINER":
        require(_get(fields, 0x0040a050, "CS") == "SEPARATE", "continuity")
    if relation:
        require(_get(fields, 0x0040a010, "CS") == relation, "relationship")


def _expected(conclusion):
    absent = "No quantitative lesion measurement available." in conclusion
    physical = not absent and "Physical scale unavailable." not in conclusion
    vessels = "VDI unavailable." not in conclusion
    require(absent == (not physical and not vessels), "inconsistent missing measurements")
    require("Session events." in conclusion and
            (("BBPS unavailable." in conclusion) != ("BBPS proxy." in conclusion)), "event context")
    tool = "Tool present." in conclusion
    assessed = tool or "Tool absent." in conclusion
    require(not assessed or (("Nominal tip distance." in conclusion) !=
                             ("Tip distance unavailable." in conclusion)), "tool distance state")
    require("2D mosaic proxy." in conclusion and
            (("Research phenotype." in conclusion) != ("Phenotype unavailable." in conclusion)), "mosaic context")
    return [*(METRICS if physical else ()), *([VDI] if vessels else []),
            *(key for key in EVENT_METRICS if key != "bbps-score" or "BBPS proxy." in conclusion),
            *(OPTICS_METRICS if "2D lumen proxy." in conclusion else ()),
            *(WORKFLOW_METRICS if "Workflow proxy." in conclusion else ()),
            *(["tool-present", "tool-interaction-active"] if assessed else []),
            *(["tool-tip-x", "tool-tip-y"] if tool else []),
            *(["tool-lesion-distance-mm"] if tool and "Nominal tip distance." in conclusion else []),
            "lumen-coverage-pct", "lumen-keyframes-count",
            *(["paris-class-code", "nice-class-code"] if "Research phenotype." in conclusion else []),
            *(SPECULAR_METRICS if "Specular interpolation metrics." in conclusion else ()),
            *(["boundary-uncertainty-score"] if "Edge measured." in conclusion else []),
            *(["contour-uncertainty-mm", "size-risk-tier"] if "Size interval available." in conclusion else [])]


def _values(values):
    for key, value in values.items():
        require(type(value) in (int, float) and math.isfinite(value), "invalid number")
        if key in ("tool-present", "tool-interaction-active"):
            require(value in (0, 1) and value <= values["tool-present"], "instrument flag")
            continue
        if key == "tool-lesion-distance-mm":
            require(value >= 0 and values["tool-present"], "tip distance")
            continue
        if key in BOUNDARY_METRICS:
            require(0 <= value <= 1 if key == "boundary-uncertainty-score" else
                    value in (1, 2, 3) if key == "size-risk-tier" else value > 0, "boundary measurement")
            continue
        if key in SPECULAR_METRICS:
            require(value >= 0 and (key == "specular-restore-ms" or int(value) == value < 2**32),
                    "specular measurement")
            require(values["specular-restore-active"] in (0, 1) and
                    (values["specular-restore-active"] or value == 0), "specular state")
            continue
        if key in MOSAIC_METRICS:
            if key == "lumen-coverage-pct":
                require(0 <= value <= 100, "mosaic ratio")
            elif key == "lumen-keyframes-count":
                require(int(value) == value and 0 <= value < 2**32, "keyframes")
            else:
                require(value in range(1, 3 if key == "paris-class-code" else 4), "class code")
            continue
        if key in WORKFLOW_METRICS:
            require(value >= 0 and (key == "effective-withdrawal-sec" or
                    int(value) == value <= (4 if key == "workflow-phase" else 24)), "workflow range")
            continue
        if key in EVENT_METRICS:
            require(0 <= value <= 3 if key == "bbps-score" else 0 <= value < 2**32 and int(value) == value,
                    "invalid event metric")
            continue
        ratio = EXPORT_METRICS[key][2] == "1"
        require(0 <= value <= 1 if ratio else value > 0, "invalid measurement range")
    return values


def _check_timeline(starts, values, target):
    require(bool(starts) == ("workflow-phase" in values), "workflow context")
    previous = -1
    for phase, frame, pts in starts:
        require(phase in PHASES and type(frame) is int and frame > previous and type(pts) is int, "phase start")
        previous = frame
    if starts:
        require(PHASES[int(values["workflow-phase"])] == starts[-1][0], "last phase")
    if target is not None:
        target.extend(starts)


def validate_sr(raw, timeline=None, multi=None):
    require(raw[:132] == bytes(128) + b"DICM" and len(raw) >= 144, "Part 10 preamble")
    fields = _dataset(raw, 132, len(raw))
    meta_end = 144 + _get(fields, 0x00020000, "UL")
    require(meta_end + 4 <= len(raw) and raw[meta_end:meta_end+4] == b"\x08\0\x05\0", "meta length")
    require(_get(fields, 0x00020001, "OB") == b"\0\1" and
            _get(fields, 0x00020010, "UI") == TRANSFER, "file meta")
    require(_get(fields, 0x00020002, "UI") == _get(fields, 0x00080016, "UI") == SOP, "SR SOP class")
    instance = _get(fields, 0x00080018, "UI")
    require(instance == _get(fields, 0x00020003, "UI") and
            len({instance, _get(fields, 0x0020000d, "UI"), _get(fields, 0x0020000e, "UI")}) == 3, "UID links")
    require(_get(fields, 0x00080060, "CS") == "SR" and _get(fields, 0x0040a491, "CS") == "PARTIAL" and
            _get(fields, 0x0040a493, "CS") == "UNVERIFIED" and
            _get(fields, 0x0040a496, "CS") == "PRELIMINARY", "SR status")
    _content(fields, ("126000", "DCM"), "CONTAINER", None)
    _template(fields, "1500")
    children = _get(fields, 0x0040a730, "SQ")
    require(len(children) in (5, 6), "root content")
    lang, observer, device, procedure, *imaging, evaluation = children
    _content(lang, ("121049", "DCM"), "CODE", "HAS CONCEPT MOD")
    _content(observer, ("121005", "DCM"), "CODE", "HAS OBS CONTEXT")
    _content(device, ("121012", "DCM"), "UIDREF", "HAS OBS CONTEXT")
    _content(procedure, ("121058", "DCM"), "CODE", "HAS CONCEPT MOD")
    require(_code(lang, 0x0040a168) == ("en", "RFC5646") and
            _code(observer, 0x0040a168) == ("121007", "DCM") and _get(device, 0x0040a124, "UI") and
            _code(procedure, 0x0040a168) == ("ENDOSCOPY", "99RT"), "observer or procedure")
    _content(evaluation, ("C0034375", "UMLS"), "CONTAINER")
    note, *events = _get(evaluation, 0x0040a730, "SQ")
    starts = []
    if events and _code(events[0]) == ("SAFE-FIRST", "99RT"):
        require(len(events) >= 3, "multi-lesion metadata")
        fields_text = []
        for entry, code in zip(events[:3], ("SAFE-FIRST", "LESION-COUNT", "LESION-RESCUE"), strict=True):
            _content(entry, (code, "99RT"), "TEXT")
            fields_text.append(_get(entry, 0x0040a160, "UT"))
        mode, active, rescued = fields_text
        require(mode in ("on", "off") and re.fullmatch("[0-8]", active) and
                re.fullmatch("[0-9]{1,10}", rescued) and int(rescued) < 2**32, "multi-lesion values")
        if multi is not None:
            multi.update(safety_first_active=mode == "on", active_lesion_count=int(active),
                         small_lesion_rescued_count=int(rescued))
        events = events[3:]
    for event in events:
        _content(event, ("PHASE-START", "99RT"), "TEXT")
        match = re.fullmatch(r"([A-Z_]+) frame=(\d+) pts_us=(-?\d+)", _get(event, 0x0040a160, "UT"))
        require(match, "phase text")
        starts.append((match[1], int(match[2]), int(match[3])))
    _content(note, ("121106", "DCM"), "TEXT")
    conclusion = _get(note, 0x0040a160, "UT")
    expected = _expected(conclusion)
    require(bool(expected) == bool(imaging), "missing data must omit measurements")
    # 沿所有序列计数，拒绝把数值偷偷塞到缺测分支、额外序列或注释下。
    def count(ds, tag):
        return int(tag in ds) + sum(count(child, tag) for vr, seq in ds.values() if vr == "SQ" for child in seq)
    absent = [k for k in MOSAIC_METRICS if k not in expected]
    if "Boundary proxy." in conclusion:
        absent.extend(k for k in BOUNDARY_METRICS if k not in expected)
    require(count(fields, 0x0040a300) == len(expected) + len(absent) and
            count(fields, 0x0040a301) == len(absent), "numeric value qualifiers")
    for tag in (0x0040a30a, 0x004008ea):
        require(count(fields, tag) == len(expected), "unexpected numeric content")
    values = {}
    if imaging:
        _content(imaging[0], ("126010", "DCM"), "CONTAINER")
        group = _one(imaging[0], 0x0040a730)
        _content(group, ("125007", "DCM"), "CONTAINER")
        _template(group, "1501")
        identifier, uid, *numbers = _get(group, 0x0040a730, "SQ")
        _content(identifier, ("112039", "DCM"), "TEXT", "HAS OBS CONTEXT")
        _content(uid, ("112040", "DCM"), "UIDREF", "HAS OBS CONTEXT")
        require(_get(identifier, 0x0040a160, "UT") + "." in conclusion and _get(uid, 0x0040a124, "UI"),
                "tracking reference")
        order = [key for key in expected if key not in SPECULAR_METRICS and key not in BOUNDARY_METRICS]
        order.extend(key for key in absent if key in MOSAIC_METRICS)
        order.extend(key for key in expected if key in SPECULAR_METRICS)
        order.extend(key for key in BOUNDARY_METRICS if key in expected or key in absent)
        for item, key in zip(numbers, order, strict=True):
            code, scheme, unit, _ = EXPORT_METRICS[key]
            _content(item, (code, scheme), "NUM")
            if key in absent:
                qualifier = "NO-BOUNDARY" if key in BOUNDARY_METRICS else "NO-PHENOTYPE"
                require(not _get(item, 0x0040a300, "SQ") and
                        _code(item, 0x0040a301) == (qualifier, "99RT"), "missing quantitative value")
                continue
            measurement = _one(item, 0x0040a300)
            require(_code(measurement, 0x004008ea) == (unit, "UCUM"), "units")
            values[key] = float(_get(measurement, 0x0040a30a, "DS"))
    _check_timeline(starts, _values(values), timeline)
    return values


def validate_fhir(bundle, timeline=None, multi=None):
    require((bundle["resourceType"], bundle["type"]) == ("Bundle", "collection"), "R4 collection")
    resources = {entry["fullUrl"]: entry["resource"] for entry in bundle["entry"]}
    require(len(resources) == len(bundle["entry"]) == 2 + len(EXPORT_METRICS) and
            all(u.startswith("urn:oid:") and UID.fullmatch(u[8:]) for u in resources), "fullUrl")
    patient, = [url for url, r in resources.items() if r["resourceType"] == "Patient"]
    report, = [r for r in resources.values() if r["resourceType"] == "DiagnosticReport"]
    require(report["subject"]["reference"] == patient and report["status"] == "preliminary" and
            report["code"]["text"], "DiagnosticReport")
    refs = [ref["reference"] for ref in report["result"]]
    require(len(set(refs)) == len(refs) == len(EXPORT_METRICS) and set(refs) ==
            {u for u, r in resources.items() if r["resourceType"] == "Observation"}, "result references")
    exts = {e["url"]: e for e in report["extension"]}
    if "urn:rt:safety-first-active" in exts:
        mode = exts["urn:rt:safety-first-active"]["valueBoolean"]
        active = exts["urn:rt:active-lesion-count"]["valueUnsignedInt"]
        rescued = exts["urn:rt:small-lesion-rescued-count"]["valueDecimal"]
        require(type(mode) is bool and type(active) is int and 0 <= active <= 8 and
                type(rescued) is int and 0 <= rescued < 2**32, "multi-lesion values")
        if multi is not None:
            multi.update(safety_first_active=mode, active_lesion_count=active, small_lesion_rescued_count=rescued)
    frame = exts["urn:rt:frame-index"]["valueInteger"]
    require(type(frame) is int and frame >= 0 and f"Frame {frame}." in report["conclusion"] and
            type(exts["urn:rt:clinical-interlock-active"]["valueBoolean"]) is bool and
            exts["urn:rt:audit-chain-length"]["valueUnsignedInt"] >= 0, "frame context")
    expected = _expected(report["conclusion"])
    values = {}
    require({resources[u]["id"] for u in refs} == set(EXPORT_METRICS), "Observation ids")
    for url in refs:
        obs = resources[url]
        key = obs["id"]
        missing = key not in expected
        code, scheme, unit, _ = EXPORT_METRICS[key]
        coding, = obs["code"]["coding"]
        system = "http://snomed.info/sct" if scheme == "SCT" else "urn:oid:2.25.302199375853876581044428656319861219044"
        require(obs["subject"]["reference"] == patient and obs["status"] == "preliminary" and
                coding["code"] == code and coding["system"] == system, "Observation")
        require({k for k in obs if k.startswith("value")} == (set() if missing else {"valueQuantity"}) and
                ("dataAbsentReason" in obs) == missing, "value[x] or absent reason")
        if missing:
            reason, = obs["dataAbsentReason"]["coding"]
            require(reason["code"] == "unknown" and
                    reason["system"] == "http://terminology.hl7.org/CodeSystem/data-absent-reason", "absent reason")
        else:
            q = obs["valueQuantity"]
            require(q["system"] == "http://unitsofmeasure.org" and q["code"] == q["unit"] == unit, "UCUM")
            values[key] = q["value"]
    starts = []
    for ext in report["extension"]:
        if ext["url"] == "urn:rt:workflow-phase-start":
            fields = {e["url"]: e for e in ext["extension"]}
            starts.append((fields["phase"]["valueCode"], fields["frame-index"]["valueInteger"],
                           fields["pts-us"]["valueDecimal"]))
    _check_timeline(starts, _values(values), timeline)
    return values


def compare_exports(sr, bundle, telemetry):
    sr_starts, fhir_starts = [], []
    sr_multi, fhir_multi = {}, {}
    values = validate_sr(sr, sr_starts, sr_multi)
    fhir = validate_fhir(bundle, fhir_starts, fhir_multi)
    require(sr_multi == fhir_multi, "multi-lesion export mismatch")
    if "safety_first_active" in telemetry:
        require(sr_multi and all(telemetry[k] == v for k, v in sr_multi.items()), "multi-lesion telemetry")
    require(sr_starts == fhir_starts, "phase timeline mismatch")
    # Legacy callers request only their original projection. The async count can change between reads.
    if "workflow_phase" not in telemetry:
        for key in WORKFLOW_METRICS:
            values.pop(key, None)
            fhir.pop(key, None)
    require(values == fhir, "SR and FHIR disagree")
    if "boundary_uncertainty_score" not in telemetry:
        for key in BOUNDARY_METRICS:
            values.pop(key, None)
    if "specular_restore_active" not in telemetry:
        for key in SPECULAR_METRICS:
            values.pop(key, None)
    if "lumen_coverage_pct" not in telemetry:
        for key in MOSAIC_METRICS:
            values.pop(key, None)
    if "tool_present" not in telemetry:
        for key in TOOL_METRICS:
            values.pop(key, None)
    expected = {key: telemetry[field] for key, (*_, field) in METRICS.items()} if telemetry["lesion_area_mm2"] else {}
    if telemetry["vascular_density_index"] is not None:
        expected[VDI] = telemetry["vascular_density_index"]
    expected.update({key: telemetry[field] for key, (*_, field) in EVENT_METRICS.items()
                     if telemetry[field] is not None})
    if "workflow_phase" in telemetry:
        expected.update({key: telemetry[field] for key, (*_, field) in WORKFLOW_METRICS.items()})
    if "tool_present" in telemetry:
        expected.update({key: telemetry[field] for key, (*_, field) in TOOL_METRICS.items()
                         if telemetry[field] is not None})
    if "lumen_coverage_pct" in telemetry:
        expected.update({key: telemetry[field] for key, (*_, field) in MOSAIC_METRICS.items()
                         if telemetry[field] is not None})
    if "boundary_uncertainty_score" in telemetry:
        expected.update({key: telemetry[field] for key, (*_, field) in BOUNDARY_METRICS.items()
                         if telemetry[field] > (0 if field == "size_risk_tier" else -1)})
    if "specular_restore_active" in telemetry:
        expected.update({key: telemetry[field] for key, (*_, field) in SPECULAR_METRICS.items()})
    if telemetry.get("optics_comp_ms", 0) > 0:
        expected.update({key: telemetry[field] for key, (*_, field) in OPTICS_METRICS.items()})
    require(values.keys() == expected.keys() and all(math.isclose(v, expected[k], rel_tol=1e-7)
                                                     for k, v in values.items()), "export differs from frame telemetry")
    return values
