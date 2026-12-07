# mypy: allow-untyped-defs
"""Text and HTML views of allocator snapshots.

The snapshot dictionary is the one returned by
:func:`tensorplay.cuda.memory._snapshot`.  Every view here works without
third-party packages: the text views (``segsum``, ``trace``) print directly,
the flamegraph views (``segments``, ``memory``, ``compare``) draw an SVG with
a built-in renderer when a local ``flamegraph.pl`` is not usable, and the
timeline views (``trace_plot``, ``segment_plot``) emit a self-contained HTML
page with no network asset.

This module is also usable as a script::

    python -m tensorplay.cuda._memory_viz stats   dump.pickle
    python -m tensorplay.cuda._memory_viz trace   dump.pickle
    python -m tensorplay.cuda._memory_viz segments dump.pickle -o out.svg
"""

import base64
import html
import io
import json
import operator
import os
import pickle
import subprocess
import sys
import warnings
import zlib
from functools import lru_cache
from itertools import groupby
from typing import Any


cache = lru_cache(None)

__all__ = [
    "format_flamegraph",
    "segments",
    "memory",
    "compare",
    "segsum",
    "trace",
    "trace_plot",
    "segment_plot",
    "profile_plot",
]


def _frame_fmt(f, full_filename=False):
    i = f["line"]
    fname = f["filename"]
    if not full_filename:
        fname = fname.split("/")[-1]
    func = f["name"]

    # The folded-stack format is semicolon separated, one record per line, and
    # ends with an integer weight, so those characters cannot appear inside a
    # frame label.
    def clean(text):
        return text.replace(";", ":").replace("\n", " ").replace("\r", " ")

    return f"{clean(fname)}:{i}:{clean(func)}"


@cache
def _frame_filter(name, filename):
    # Frames belonging to the capture plumbing itself carry no user signal.
    omit_functions = ["_start", "__libc_start_main", "PyEval_", "PyObject_"]
    omit_filenames = [
        "pythonrun.c",
        "Modules/main.c",
        "Objects/call.c",
        "Objects/methodobject.c",
        "pycore_ceval.h",
        "ceval.c",
        "cpython/abstract.h",
    ]
    for fn in omit_functions:
        if fn in name:
            return False
    for fn in omit_filenames:
        if fn in filename:
            return False
    return True


def _frames_fmt(frames, full_filename=False, reverse=False):
    if reverse:
        frames = reversed(frames)
    return [
        _frame_fmt(f, full_filename)
        for f in frames
        if _frame_filter(f["name"], f["filename"])
    ]


def _block_extra_legacy(b):
    if "history" in b:
        frames = b["history"][0].get("frames", [])
        real_size = b["history"][0]["real_size"]
    else:
        real_size = b.get("requested_size", b["size"])
        frames = []
    return frames, real_size


def _block_extra(b):
    if "frames" not in b:
        return _block_extra_legacy(b)
    return b["frames"], b["requested_size"]


_FLAME_COLORS = (
    "#a6cee3",
    "#b2df8a",
    "#fb9a99",
    "#fdbf6f",
    "#cab2d6",
    "#e31a1c",
    "#33a02c",
    "#7fc97f",
    "#beaed4",
    "#fdc086",
    "#ffff99",
    "#386cb0",
    "#f0027f",
    "#bf5b17",
    "#666666",
)

_FLAME_SCRIPT_URL = (
    "https://raw.githubusercontent.com/brendangregg/FlameGraph/master/flamegraph.pl"
)


def _flame_color(name):
    return _FLAME_COLORS[zlib.crc32(name.encode("utf-8")) % len(_FLAME_COLORS)]


def _flame_tree(flamegraph_lines):
    """Rebuild the folded-stack tree, accumulating weight on every ancestor."""
    root = {"name": "", "value": 0, "children": {}}
    for line in flamegraph_lines.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            stack, value = line.rsplit(" ", 1)
            value = int(value)
        except ValueError:
            continue
        if value <= 0:
            continue
        node = root
        node["value"] += value
        for part in stack.split(";"):
            child = node["children"].get(part)
            if child is None:
                child = {"name": part, "value": 0, "children": {}}
                node["children"][part] = child
            node = child
            node["value"] += value
    return root


def _flame_layout(node, depth, x, out):
    for child in sorted(node["children"].values(), key=lambda c: -c["value"]):
        out.append((depth, x, child["value"], child["name"]))
        _flame_layout(child, depth + 1, x, out)
        x += child["value"]


def _render_flamegraph_svg(flamegraph_lines, title="memory"):
    """Draw folded stacks as an SVG without any external tool."""
    root = _flame_tree(flamegraph_lines)
    total = root["value"]
    width = 1200
    frame_height = 18
    font_size = 12
    rects = []
    if total:
        _flame_layout(root, 0, 0, rects)
    max_depth = max((depth for depth, *_ in rects), default=0)
    height = max(40, (max_depth + 1) * frame_height + 24)
    scale = (width - 2) / total if total else 0.0

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" font-family="monospace" font-size="{font_size}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="4" y="16" font-size="14">{html.escape(title)}'
        f" - {_format_size(total)}</text>",
    ]
    for depth, x, value, name in rects:
        w = value * scale
        if w < 1:
            continue
        px = 1 + x * scale
        py = 22 + depth * frame_height
        label = name
        max_chars = int(w / (font_size * 0.62))
        if max_chars < 3:
            label = ""
        elif len(label) > max_chars:
            label = label[: max_chars - 2] + ".."
        out.append(
            f"<g><title>{html.escape(name)} ({_format_size(value)})</title>"
            f'<rect x="{px:.2f}" y="{py}" width="{max(w - 0.5, 0.5):.2f}" '
            f'height="{frame_height - 1}" fill="{_flame_color(name)}" '
            'stroke="#ffffff" stroke-width="0.5"/>'
        )
        if label:
            out.append(
                f'<text x="{px + 2:.2f}" y="{py + frame_height - 5}" '
                f'fill="#111111">{html.escape(label)}</text>'
            )
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def _resolve_flamegraph_script(flamegraph_script):
    """Return a usable flamegraph.pl path, or ``None`` when unavailable."""
    if flamegraph_script is not None:
        return flamegraph_script if os.path.exists(flamegraph_script) else None
    cache_dir = os.path.expanduser("~/.cache/")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "flamegraph.pl")
    if os.path.exists(path):
        return path
    try:
        import tempfile
        import urllib.request

        fd, tmp_name = tempfile.mkstemp(suffix=".pl", dir=cache_dir)
        os.close(fd)
        try:
            urllib.request.urlretrieve(_FLAME_SCRIPT_URL, tmp_name)
            os.chmod(tmp_name, 0o755)
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
    except OSError:
        return None
    return path


def format_flamegraph(flamegraph_lines, flamegraph_script=None):
    """Render folded stacks to an SVG string.

    A local ``flamegraph.pl`` is used when one is available (fetching it once
    into the cache directory on first use); otherwise the built-in renderer
    draws the same stacks so the text views work fully offline.
    """
    if not flamegraph_lines.strip():
        return _render_flamegraph_svg("", title="memory")
    script = _resolve_flamegraph_script(flamegraph_script)
    if script is None:
        return _render_flamegraph_svg(flamegraph_lines)
    try:
        completed = subprocess.run(
            [script, "--countname", "bytes"],
            input=flamegraph_lines,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return _render_flamegraph_svg(flamegraph_lines)
    if completed.returncode != 0 or not completed.stdout.strip():
        return _render_flamegraph_svg(flamegraph_lines)
    return completed.stdout


def _write_blocks(f, prefix, blocks):
    def frames_fragment(frames):
        if not frames:
            return "<non-python>"
        return ";".join(_frames_fmt(frames, reverse=True))

    for b in blocks:
        if "history" not in b:
            frames, accounted_for_size = _block_extra(b)
            f.write(
                f"{prefix};{b['state']};{frames_fragment(frames)} {accounted_for_size}\n"
            )
        else:
            accounted_for_size = 0
            for h in b["history"]:
                sz = h["real_size"]
                accounted_for_size += sz
                if "frames" in h:
                    frames = h["frames"]
                    f.write(f"{prefix};{b['state']};{frames_fragment(frames)} {sz}\n")
                else:
                    f.write(f"{prefix};{b['state']};<no-context> {sz}\n")
        gaps = b["size"] - accounted_for_size
        if gaps > 0:
            f.write(f"{prefix};{b['state']};<gaps> {gaps}\n")


def segments(snapshot, format_flamegraph=format_flamegraph):
    f = io.StringIO()
    for seg in snapshot["segments"]:
        prefix = f"stream_{seg['stream']};seg_{seg['address']}"
        _write_blocks(f, prefix, seg["blocks"])
    return format_flamegraph(f.getvalue())


def memory(snapshot, format_flamegraph=format_flamegraph):
    f = io.StringIO()
    for seg in snapshot["segments"]:
        prefix = f"stream_{seg['stream']}"
        _write_blocks(f, prefix, seg["blocks"])
    return format_flamegraph(f.getvalue())


def compare(before, after, format_flamegraph=format_flamegraph):
    def _seg_key(seg):
        return (seg["address"], seg["total_size"])

    def _seg_info(seg):
        return f"stream_{seg['stream']};seg_{seg['address']}"

    f = io.StringIO()

    before_segs = {_seg_key(seg) for seg in before}
    after_segs = {_seg_key(seg) for seg in after}

    print(f"only_before = {[a for a, _ in (before_segs - after_segs)]}")
    print(f"only_after = {[a for a, _ in (after_segs - before_segs)]}")

    for seg in before:
        if _seg_key(seg) not in after_segs:
            _write_blocks(f, f"only_before;{_seg_info(seg)}", seg["blocks"])

    for seg in after:
        if _seg_key(seg) not in before_segs:
            _write_blocks(f, f"only_after;{_seg_info(seg)}", seg["blocks"])

    return format_flamegraph(f.getvalue())


def _format_size(num):
    for unit in ["", "Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "Zi"]:
        if abs(num) < 1024.0:
            return f"{num:3.1f}{unit}B"
        num /= 1024.0
    return f"{num:.1f}YiB"


class Bytes:
    def __init__(self, value):
        self.value = value

    def __add__(self, rhs):
        return Bytes(self.value + rhs)

    def __repr__(self):
        return _format_size(self.value)


def calc_active(seg):
    return sum(b["size"] for b in seg["blocks"] if b["state"] == "active_allocated")


def _report_free(free_external, free_internal):
    total = free_external + free_internal
    suffix = ""
    if total != 0:
        pct = (free_internal / total) * 100
        suffix = f" ({pct:.1f}% internal)"
    return f"{Bytes(total)}{suffix}"


PAGE_SIZE = 1024 * 1024 * 20
legend = f"""\

Legend:
    [a     ] - a segment in the allocator
     ^-- a page {Bytes(PAGE_SIZE)} of memory in the segment
    a-z: pages filled with a single block's content
    ' ': page is completely free
    *: page if completely full with multiple blocks
    0-9: page is partially full with tensors of multiple blocks (9 == 90% full)
    (X% internal) - of the free memory, X% is free because we rounded the size of the allocation.
"""


def segsum(data):
    r"""Visually report how the allocator has filled its segments.

    Free fragments appear as gaps in the printout, which helps when debugging
    fragmentation.  Internal free memory comes from rounding the requested
    size up; external free memory is the gap between allocations in a segment.

    Args:
        data: snapshot dictionary created from ``_snapshot()``
    """
    out = io.StringIO()
    out.write(f"Summary of segments >= {Bytes(PAGE_SIZE)} in size\n")
    total_reserved = 0
    total_allocated = 0
    free_external = 0
    free_internal = 0
    for seg in sorted(
        data["segments"], key=lambda x: (x["total_size"], calc_active(x))
    ):
        total_reserved += seg["total_size"]

        seg_free_external = 0
        seg_free_internal = 0
        seg_allocated = 0
        all_ranges = []
        boffset = 0
        for b in seg["blocks"]:
            active = b["state"] == "active_allocated"
            if active:
                _, allocated_size = _block_extra(b)
                all_ranges.append((boffset, allocated_size, True))
                seg_allocated += allocated_size
                seg_free_internal += b["size"] - allocated_size
            else:
                seg_free_external += b["size"]

            boffset += b["size"]

        total_allocated += seg_allocated
        free_external += seg_free_external
        free_internal += seg_free_internal

        nseg = (seg["total_size"] - 1) // PAGE_SIZE + 1
        occupied = [" " for _ in range(nseg)]
        frac = [0.0 for _ in range(nseg)]
        active_size = 0
        for i, (start_, size, active) in enumerate(all_ranges):
            active_size += size
            finish_ = start_ + size
            start = start_ // PAGE_SIZE
            finish = (finish_ - 1) // PAGE_SIZE + 1
            m = chr(ord("a" if active else "A") + (i % 26))
            for j in range(start, finish):
                s = max(start_, j * PAGE_SIZE)
                e = min(finish_, (j + 1) * PAGE_SIZE)
                frac[j] += (e - s) / PAGE_SIZE
                if occupied[j] != " ":
                    occupied[j] = "0123456789*"[int(frac[j] * 10)]
                else:
                    occupied[j] = m
        body = "".join(occupied)
        if seg_free_external + seg_free_internal + seg_allocated != seg["total_size"]:
            raise AssertionError(
                f"Segment size mismatch: {seg_free_external} + {seg_free_internal} + {seg_allocated} != {seg['total_size']}"
            )
        stream = f" stream_{seg['stream']}" if seg["stream"] != 0 else ""
        if seg["total_size"] >= PAGE_SIZE:
            out.write(
                f"[{body}] {Bytes(seg['total_size'])} allocated, "
                f"{_report_free(seg_free_external, seg_free_internal)} free{stream}\n"
            )
    out.write(f"segments: {len(data['segments'])}\n")
    out.write(f"total_reserved: {Bytes(total_reserved)}\n")
    out.write(f"total_allocated: {Bytes(total_allocated)}\n")
    out.write(f"total_free: {_report_free(free_external, free_internal)}\n")
    out.write(legend)
    if free_internal + free_external + total_allocated != total_reserved:
        raise AssertionError(
            f"Memory accounting error: {free_internal} + {free_external} + {total_allocated} != {total_reserved}"
        )
    return out.getvalue()


def trace(data):
    out = io.StringIO()

    def format(entries):
        segment_intervals: list = []
        segment_addr_to_name = {}
        allocation_addr_to_name = {}

        free_names: list = []
        next_name = 0

        def _name():
            nonlocal next_name
            if free_names:
                return free_names.pop()
            r, m = next_name // 26, next_name % 26
            next_name += 1
            return f"{chr(ord('a') + m)}{'' if r == 0 else r}"

        def find_segment(addr):
            for name, saddr, size in segment_intervals:
                if addr >= saddr and addr < saddr + size:
                    return name, saddr
            for i, seg in enumerate(data["segments"]):
                saddr = seg["address"]
                size = seg["allocated_size"]
                if addr >= saddr and addr < saddr + size:
                    return f"seg_{i}", saddr
            return None, None

        count = 0
        out.write(f"{len(entries)} entries\n")

        total_reserved = 0
        for seg in data["segments"]:
            total_reserved += seg["total_size"]

        for e in entries:
            if e["action"] == "alloc":
                addr, size = e["addr"], e["size"]
                n = _name()
                seg_name, seg_addr = find_segment(addr)
                if seg_name is None:
                    seg_name = "MEM"
                    offset = addr
                else:
                    offset = addr - seg_addr
                out.write(f"{n} = {seg_name}[{offset}:{Bytes(size)}]\n")
                allocation_addr_to_name[addr] = (n, size, count)
                count += size
            elif e["action"] == "free_requested":
                addr, size = e["addr"], e["size"]
                name, _, _ = allocation_addr_to_name.get(addr, (addr, None, None))
                out.write(f"del {name} # {Bytes(size)}\n")
            elif e["action"] == "free_completed":
                addr, size = e["addr"], e["size"]
                count -= size
                name, _, _ = allocation_addr_to_name.get(addr, (addr, None, None))
                out.write(f"# free completed for {name} {Bytes(size)}\n")
                if name in allocation_addr_to_name:
                    free_names.append(name)
                    del allocation_addr_to_name[name]
            elif e["action"] == "segment_alloc":
                addr, size = e["addr"], e["size"]
                name = _name()
                out.write(f"{name} = cudaMalloc({addr}, {Bytes(size)})\n")
                segment_intervals.append((name, addr, size))
                segment_addr_to_name[addr] = name
            elif e["action"] == "segment_free":
                addr, size = e["addr"], e["size"]
                name = segment_addr_to_name.get(addr, addr)
                out.write(f"cudaFree({name}) # {Bytes(size)}\n")
                if name in segment_addr_to_name:
                    free_names.append(name)
                    del segment_addr_to_name[name]
            elif e["action"] == "oom":
                size = e["size"]
                free = e["device_free"]
                out.write(
                    f"raise OutOfMemoryError # {Bytes(size)} requested, {Bytes(free)} free in CUDA\n"
                )
            elif e["action"] == "annotate":
                addr = e["addr"]
                name, _, _ = allocation_addr_to_name.get(addr, (addr, None, None))
                out.write(f"# annotate {name}: {e['user_metadata']}\n")
            else:
                out.write(f"{e}\n")
        out.write(f"TOTAL MEM: {Bytes(count)}")

    for i, d in enumerate(data["device_traces"]):
        if d:
            out.write(f"Device {i} ----------------\n")
            format(d)
    return out.getvalue()


def filter_alloc_free_pairs(data):
    for dev_id in range(len(data["device_traces"])):
        filter_set = set()
        alloc_map = {}
        free_requested = set()
        for idx, event in enumerate(data["device_traces"][dev_id]):
            if event["action"] == "alloc":
                alloc_map[event["addr"]] = idx
            elif event["action"] == "free_requested":
                free_requested.add(event["addr"])
                if alloc_map.get(event["addr"]) is not None:
                    filter_set.add(idx)
                    filter_set.add(alloc_map[event["addr"]])
                    alloc_map.pop(event["addr"])
            elif event["action"] == "free_completed":
                if event["addr"] in free_requested:
                    free_requested.remove(event["addr"])
                    filter_set.add(idx)

        if filter_set:
            data["device_traces"][dev_id] = [
                event
                for idx, event in enumerate(data["device_traces"][dev_id])
                if idx not in filter_set
            ]

    return data


# Self-contained SVG viewer.  No external script is loaded; the snapshot is
# embedded as JSON and rendered in the browser.
_VIEWER_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 16px; color: #222; }}
  h1 {{ font-size: 18px; margin: 0 0 8px 0; }}
  .hint {{ color: #666; font-size: 12px; margin-bottom: 8px; }}
  svg {{ border: 1px solid #d0d0d0; background: #fafafa; }}
  .blk {{ stroke: #444; stroke-width: 0.5; }}
  .legend span {{ display: inline-block; margin-right: 14px; font-size: 12px; }}
  .sw {{ display: inline-block; width: 12px; height: 12px; vertical-align: -2px; margin-right: 4px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="hint">Hover a block for its allocation site. All sizes in bytes.</div>
<div class="legend">
  <span><i class="sw" style="background:#7bc47f"></i>allocated</span>
  <span><i class="sw" style="background:#e6b566"></i>pending free</span>
  <span><i class="sw" style="background:#d9d9d9"></i>inactive</span>
</div>
<div id="root"></div>
<script>
const DATA = {data_json};
const KIND = {kind_json};
const DEVICE = {device_json};

function esc(s) {{ return String(s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]); }}

function frameText(frames) {{
  if (!frames || !frames.length) return "<no-context>";
  return frames.map(f => `${{f.filename}}:${{f.line}}:${{f.name}}`).join("\\n");
}}

function colorFor(state) {{
  if (state === "active_allocated") return "#7bc47f";
  if (state === "active_pending_free" || state === "active_awaiting_free") return "#e6b566";
  return "#d9d9d9";
}}

function pickDevice() {{
  if (DEVICE !== null) return DEVICE;
  const traces = DATA.device_traces || [];
  for (let i = 0; i < traces.length; i++) if (traces[i] && traces[i].length) return i;
  return null;
}}

function renderSnapshotBlocks() {{
  const segs = (DATA.segments || []).filter(s => s.blocks && s.blocks.length);
  if (!segs.length) return "<p>No segments in snapshot.</p>";
  const rowH = 34, pad = 12, labelW = 150;
  const width = 1200, height = pad * 2 + segs.length * rowH;
  let svg = `<svg width="${{width}}" height="${{height}}">`;
  const total = segs.reduce((a, s) => a + s.total_size, 0) || 1;
  segs.forEach((seg, row) => {{
    const y = pad + row * rowH;
    let x = labelW;
    svg += `<text x="4" y="${{y + 20}}" font-size="11">seg ${{seg.address}} (${{seg.total_size}})</text>`;
    seg.blocks.forEach(b => {{
      const w = Math.max(0.5, (b.size / total) * (width - labelW - pad));
      svg += `<rect class="blk" x="${{x}}" y="${{y}}" width="${{w}}" height="24" fill="${{colorFor(b.state)}}">`;
      svg += `<title>state=${{b.state}}\\nsize=${{b.size}}\\nrequested=${{b.requested_size || 0}}\\n${{esc(frameText(b.frames))}}</title></rect>`;
      x += w;
    }});
  }});
  svg += "</svg>";
  return svg;
}}

function renderTimeline() {{
  const dev = pickDevice();
  if (dev === null) return renderSnapshotBlocks();
  const entries = DATA.device_traces[dev] || [];
  if (!entries.length) return renderSnapshotBlocks();
  const live = new Map();
  const intervals = [];
  let tmin = Infinity, tmax = -Infinity;
  let last = 0;
  entries.forEach((e, i) => {{
    const t = (e.time_us !== undefined) ? e.time_us : i;
    tmin = Math.min(tmin, t); tmax = Math.max(tmax, t);
    last = t;
    if (e.action === "alloc") {{
      live.set(e.addr, {{addr: e.addr, size: e.size, start: t, frames: e.frames}});
    }} else if (e.action === "free_requested" || e.action === "free_completed") {{
      const a = live.get(e.addr);
      if (a) {{ intervals.push({{...a, end: t}}); live.delete(e.addr); }}
    }}
  }});
  live.forEach(a => intervals.push({{...a, end: last}}));
  if (!intervals.length) return renderSnapshotBlocks();
  const maxSize = intervals.reduce((m, a) => Math.max(m, a.size), 1);
  if (tmax <= tmin) tmax = tmin + 1;
  const width = 1200, rowH = 12, pad = 20, labelW = 90;
  const shown = intervals.slice(-4000);
  const height = pad * 2 + shown.length * rowH;
  let svg = `<svg width="${{width}}" height="${{height}}">`;
  svg += `<text x="4" y="${{pad - 6}}" font-size="11">device ${{dev}}, ${{shown.length}} live intervals (time →)</text>`;
  shown.forEach((a, i) => {{
    const x = labelW + ((a.start - tmin) / (tmax - tmin)) * (width - labelW - pad);
    const w = Math.max(1, ((a.end - a.start) / (tmax - tmin)) * (width - labelW - pad));
    const y = pad + i * rowH;
    svg += `<rect class="blk" x="${{x}}" y="${{y}}" width="${{w}}" height="${{rowH - 2}}" fill="#7bc47f">`;
    svg += `<title>addr=${{a.addr}}\\nsize=${{a.size}}\\n${{esc(frameText(a.frames))}}</title></rect>`;
  }});
  svg += "</svg>";
  return svg;
}}

const root = document.getElementById("root");
if (KIND === "Allocator State History") root.innerHTML = renderSnapshotBlocks();
else if (KIND.indexOf("Timeline") >= 0) root.innerHTML = renderTimeline();
else root.innerHTML = renderSnapshotBlocks();
</script>
</body>
</html>
"""


def _format_viz(data, viz_kind, device):
    if device is not None:
        warnings.warn(
            "device argument is deprecated, plots now contain all device",
            FutureWarning,
            stacklevel=3,
        )
    return _VIEWER_TEMPLATE.format(
        title=html.escape(viz_kind),
        data_json=json.dumps(data, default=str),
        kind_json=json.dumps(viz_kind),
        device_json=json.dumps(device),
    )


def trace_plot(data, device=None, plot_segments=False, filter_freed=False):
    """Return HTML visualizing memory usage over time recorded by the trace.

    Args:
        data: snapshot dictionary from ``_snapshot()``.
        device: deprecated; plots contain every device.
        plot_segments: plot memory returned from cudaMalloc rather than
            individual allocations.
        filter_freed: drop alloc/free pairs that already completed, keeping
            only allocations that are still live.
    """
    if filter_freed:
        data = filter_alloc_free_pairs(data)

    return _format_viz(
        data,
        "Active Memory Timeline"
        if not plot_segments
        else "Active Cached Memory Timeline",
        device,
    )


def _profile_to_snapshot(profile):
    """Build a trace snapshot from a profiler session's memory events.

    ``profile.mem_events`` entries are ``(ts_ns, ptr, bytes, is_alloc,
    is_cuda, device, stream, tid)``.
    """
    import tensorplay as tp

    device_count = tp.cuda.device_count() if tp.cuda.is_available() else 0
    snapshot: dict[str, list[Any]] = {
        "device_traces": [[] for _ in range(device_count + 1)],
        "segments": [],
    }
    live = {}
    for ts_ns, addr, size, is_alloc, is_cuda, device, stream, _tid in getattr(
        profile, "mem_events", []
    ):
        dev = device if device >= 0 else device_count
        entry = {
            "action": "alloc" if is_alloc else "free_completed",
            "addr": int(addr),
            "size": int(size),
            "stream": int(stream),
            "device": dev,
            "time_us": ts_ns / 1000.0,
            "frames": [],
        }
        if dev >= len(snapshot["device_traces"]):
            snapshot["device_traces"].extend(
                [] for _ in range(dev + 1 - len(snapshot["device_traces"]))
            )
        snapshot["device_traces"][dev].append(entry)
        if is_alloc:
            live[int(addr)] = entry
        else:
            live.pop(int(addr), None)

    return snapshot


def profile_plot(profile, device=None):
    """Return HTML visualizing a profiler session's memory events.

    Args:
        profile: a session created with ``profile_memory=True``.
        device: deprecated; plots contain every device.
    """
    snapshot = _profile_to_snapshot(profile)
    return _format_viz(snapshot, "Active Memory Timeline", device)


def segment_plot(data: Any, device=None):
    return _format_viz(data, "Allocator State History", device)


if __name__ == "__main__":
    import argparse

    fn_name = "tensorplay.cuda.memory._snapshot()"
    pickled = f"pickled memory statistics from {fn_name}"
    parser = argparse.ArgumentParser(
        description=f"Visualize memory dumps produced by {fn_name}"
    )
    subparsers = parser.add_subparsers(dest="action")

    def _output(p):
        p.add_argument(
            "-o",
            "--output",
            default="output.svg",
            help="flamegraph svg (default: output.svg)",
        )

    description = "Print overall allocation statistics and a view of how the allocator's segments are currently filled."
    stats_a = subparsers.add_parser("stats", description=description)
    stats_a.add_argument("input", help=pickled)

    description = "Print the most recent allocation events embedded in the snapshot."
    trace_a = subparsers.add_parser("trace", description=description)
    trace_a.add_argument("input", help=pickled)

    description = "Generate a flamegraph of what memory is stored in each allocator segment."
    segments_a = subparsers.add_parser("segments", description=description)
    segments_a.add_argument("input", help=pickled)
    _output(segments_a)

    description = "Generate a flamegraph of the program locations contributing to memory usage."
    memory_a = subparsers.add_parser("memory", description=description)
    memory_a.add_argument("input", help=pickled)
    _output(memory_a)

    description = "Generate a flamegraph of segments added or removed between two snapshots."
    compare_a = subparsers.add_parser("compare", description=description)
    compare_a.add_argument("before", help=pickled)
    compare_a.add_argument("after", help=pickled)
    _output(compare_a)

    plots = (
        (
            "trace_plot",
            "Generate a visualization over time of the memory usage recorded by the trace.",
        ),
        (
            "segment_plot",
            "Visualize how allocations are packed into allocator segments.",
        ),
    )
    for cmd, description in plots:
        trace_plot_a = subparsers.add_parser(cmd, description=description)
        trace_plot_a.add_argument("input", help=pickled)
        trace_plot_a.add_argument(
            "-d",
            "--device",
            type=int,
            default=None,
            help="visualize trace from this device",
        )
        trace_plot_a.add_argument(
            "-o", "--output", default="output.html", help="output path (default: output.html)"
        )
        if cmd == "trace_plot":
            trace_plot_a.add_argument(
                "-s", "--segments", action="store_true", help="plot segments instead of allocations"
            )
            trace_plot_a.add_argument(
                "-f", "--filter_freed", action="store_true", help="keep only allocations that are still live"
            )

    args = parser.parse_args()

    def _read(name):
        if name == "-":
            data = pickle.load(sys.stdin.buffer)
        else:
            with open(name, "rb") as f:
                data = pickle.load(f)
        if isinstance(data, list):
            data = {"segments": data, "device_traces": [], "host_segments": [], "host_traces": []}
        data.setdefault("device_traces", [])
        return data

    def _write(name, data):
        with open(name, "w") as f:
            f.write(data)

    if args.action == "segments":
        _write(args.output, segments(_read(args.input)))
    elif args.action == "memory":
        _write(args.output, memory(_read(args.input)))
    elif args.action == "stats":
        print(segsum(_read(args.input)))
    elif args.action == "trace":
        print(trace(_read(args.input)))
    elif args.action == "compare":
        _write(
            args.output,
            compare(_read(args.before)["segments"], _read(args.after)["segments"]),
        )
    elif args.action == "trace_plot":
        _write(
            args.output,
            trace_plot(
                _read(args.input),
                device=args.device,
                plot_segments=args.segments,
                filter_freed=args.filter_freed,
            ),
        )
    elif args.action == "segment_plot":
        _write(args.output, segment_plot(_read(args.input), device=args.device))