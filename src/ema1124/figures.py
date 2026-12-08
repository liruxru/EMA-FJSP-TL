from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .energy_policy import StandbyResult
from .instance import Instance
from .schedule import Schedule


COLORS = ["#1E5AA8"]
LOADING = "#20A874"
UNLOADING = "#E85D3F"
TRANSPORT = "#8254C8"
STANDBY = "#ADB8C7"
WAKEUP = "#8A67AD"
MOVED_OUTLINE = "#C62828"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Helvetica.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, value: str, font: ImageFont.ImageFont) -> int:
    box = draw.textbbox((0, 0), value, font=font)
    return box[2] - box[0]


def _dashed_rectangle(draw: ImageDraw.ImageDraw, bounds: tuple[float, float, float, float],
                      color: str = MOVED_OUTLINE, dash: int = 8, gap: int = 5,
                      width: int = 3) -> None:
    x1, y1, x2, y2 = bounds
    for start_x, end_x, edge_y in ((x1, x2, y1), (x1, x2, y2)):
        cursor = start_x
        while cursor < end_x:
            draw.line((cursor, edge_y, min(cursor + dash, end_x), edge_y), fill=color, width=width)
            cursor += dash + gap
    for edge_x, start_y, end_y in ((x1, y1, y2), (x2, y1, y2)):
        cursor = start_y
        while cursor < end_y:
            draw.line((edge_x, cursor, edge_x, min(cursor + dash, end_y)), fill=color, width=width)
            cursor += dash + gap


def _draw_timeline(instance: Instance, schedule: Schedule, path: str | Path,
                   sections: tuple[str, ...], policy: StandbyResult | None = None,
                   label: str | None = None, time_limit: float | None = None,
                   highlighted_ops: frozenset[int] = frozenset()) -> None:
    if not sections or any(section not in ("machine", "tool") for section in sections):
        raise ValueError("Sections must contain machine and/or tool")
    width, left, right = 1720, 115, 75
    top, lane_height, section_gap, bottom = 160, 76, 60, 92
    lane_count = sum(instance.machines if section == "machine" else instance.tools for section in sections)
    gap_count = len(sections) - 1
    plot_bottom = top + lane_count * lane_height + gap_count * section_gap
    image = Image.new("RGB", (width, plot_bottom + bottom), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = _font(23), _font(17), _font(13)
    max_time = time_limit if time_limit is not None else max(
        schedule.objectives[0], max((r.unload_end for r in schedule.records), default=0.0)) * 1.04
    plot_width = width - left - right

    def xpos(value: float) -> float:
        return left + value / max_time * plot_width

    kind = "Combined machine-tool" if len(sections) == 2 else sections[0].capitalize()
    case_kind = "synthetic case" if instance.source.startswith("synthetic") else "benchmark-derived case"
    state = label if label is not None else ("with machine standby" if policy else "baseline")
    draw.text((left, 20), f"{instance.name} - {kind} Gantt chart ({case_kind}; {state})",
              fill="#202634", font=title_font)
    tec = policy.policy_tec if policy else schedule.objectives[1]
    draw.text((left, 58),
              f"Cmax = {schedule.objectives[0]:.2f}    TEC = {tec:.2f}    MAD-MW = {schedule.objectives[2]:.2f}",
              fill="#4B5563", font=label_font)
    legend = [(COLORS[0], "processing"), (LOADING, "tool loading"),
              (UNLOADING, "tool unloading"), (TRANSPORT, "tool transport")]
    if policy:
        legend += [(STANDBY, "machine standby"), (WAKEUP, "wakeup")]
    cursor = left
    for color, label in legend:
        draw.rectangle((cursor, 105, cursor + 17, 121), fill=color, outline="#7A8492")
        draw.text((cursor + 25, 103), label, fill="#3B4552", font=small_font)
        cursor += 250
    draw.text((cursor, 103), "7/2 = J7/T2 on M row; J7/M2 on T row",
              fill="#3B4552", font=small_font)
    if highlighted_ops:
        _dashed_rectangle(draw, (cursor, 104, cursor + 18, 122), width=2, dash=5, gap=3)
        draw.text((cursor + 25, 103), "reordered / retimed", fill="#3B4552", font=small_font)

    for tick in range(7):
        value = max_time * tick / 6
        x = xpos(value)
        draw.line((x, top - 8, x, plot_bottom), fill="#E6E9EF", width=1)
        draw.text((x - 15, plot_bottom + 14), f"{value:.0f}", fill="#586170", font=small_font)

    y = top
    for section_index, resource in enumerate(sections):
        if section_index:
            draw.line((left - 10, y - section_gap // 2, width - right, y - section_gap // 2),
                      fill="#8794A5", width=2)
        lanes = instance.machines if resource == "machine" else instance.tools
        for lane in range(lanes):
            label = f"{'M' if resource == 'machine' else 'T'}{lane + 1}"
            draw.text((27, y + 31), label, fill="#273142", font=label_font)
            draw.line((left, y + lane_height - 7, width - right, y + lane_height - 7), fill="#EBEDF1")
            records = [r for r in schedule.records if (r.machine if resource == "machine" else r.tool) == lane]
            if resource == "machine" and policy:
                for gap in policy.gaps:
                    if gap.machine != lane:
                        continue
                    draw.rectangle((xpos(gap.start), y + 27, xpos(gap.standby_end), y + 57),
                                   fill=STANDBY, outline="#6C7888")
                    draw.rectangle((xpos(gap.standby_end), y + 27, xpos(gap.end), y + 57),
                                   fill=WAKEUP, outline="#65457D")
                    if xpos(gap.standby_end) - xpos(gap.start) > 35:
                        draw.text((xpos(gap.start) + 3, y + 35), "STBY", fill="#263241", font=small_font)
            for record in records:
                if resource == "tool" and record.travel_end > record.travel_start + 1e-8:
                    draw.rectangle((xpos(record.travel_start), y + 26, xpos(record.travel_end), y + 58),
                                   fill=TRANSPORT, outline="#54318B")
                if record.load_end > record.load_start + 1e-8:
                    draw.rectangle((xpos(record.load_start), y + 26, xpos(record.load_end), y + 58),
                                   fill=LOADING, outline="#116B4C")
                if record.unload_end > record.unload_start + 1e-8:
                    draw.rectangle((xpos(record.unload_start), y + 26, xpos(record.unload_end), y + 58),
                                   fill=UNLOADING, outline="#A33C27")
                x1, x2 = xpos(record.start), xpos(record.end)
                draw.rectangle((x1, y + 23, x2, y + 61), fill=COLORS[record.job % len(COLORS)],
                               outline="#45566B", width=1)
                if record.op in highlighted_ops:
                    _dashed_rectangle(draw, (x1 - 4, y + 19, x2 + 4, y + 65))


            id_font = _font(11)
            callout_right = [left - 10, left - 10]
            for record in sorted(records, key=lambda r: (r.start, r.job, r.step)):
                code = (f"{record.job + 1}/{record.tool + 1}" if resource == "machine"
                        else f"{record.job + 1}/{record.machine + 1}")
                text_width = _text_width(draw, code, id_font)
                start, end = xpos(record.start), xpos(record.end)
                event_start = xpos(record.load_start if resource == "machine" else record.travel_start)
                event_end = xpos(record.unload_end)
                if end - start >= text_width + 5:
                    label_x = (start + end - text_width) / 2
                    draw.text((label_x, y + 35), code, fill="white", font=id_font,
                              stroke_width=1, stroke_fill="#12325B")
                elif event_end - event_start >= text_width + 5:
                    label_x = (event_start + event_end - text_width) / 2
                    draw.text((label_x, y + 35), code, fill="white", font=id_font,
                              stroke_width=1, stroke_fill="#243044")
                else:
                    band = 0 if callout_right[0] <= callout_right[1] else 1
                    center = (event_start + event_end) / 2
                    label_x = max(center - text_width / 2, callout_right[band] + 3)
                    label_x = min(label_x, width - right - text_width)
                    label_y = y + (3 if band == 0 else 61)
                    draw.text((label_x, label_y), code, fill="#263241", font=id_font)
                    callout_right[band] = label_x + text_width
                    if abs(label_x + text_width / 2 - center) > 4:
                        draw.line((center, y + 24 if band == 0 else y + 60,
                                   label_x + text_width / 2,
                                   label_y + 10 if band == 0 else label_y), fill="#65758A", width=1)
            y += lane_height
        if section_index < len(sections) - 1:
            y += section_gap
    draw.text((left + plot_width // 2 - 23, image.height - 38), "Time", fill="#3B4552", font=label_font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def save_gantt(instance: Instance, schedule: Schedule, path: str | Path, resource: str = "machine") -> None:
    _draw_timeline(instance, schedule, path, (resource,))


def save_combined_gantt(instance: Instance, schedule: Schedule, path: str | Path,
                        policy: StandbyResult | None = None, label: str | None = None,
                        time_limit: float | None = None,
                        highlighted_ops: frozenset[int] = frozenset()) -> None:
    _draw_timeline(instance, schedule, path, ("machine", "tool"), policy, label, time_limit,
                   highlighted_ops)
