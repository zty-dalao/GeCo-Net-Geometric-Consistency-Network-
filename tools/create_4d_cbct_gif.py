"""Create a deterministic 4D-CBCT acquisition and phase-binning animation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1280, 720
GANTRY_CENTER = (405, 351)
GANTRY_RX, GANTRY_RY = 185, 232
PHASE_BINS = 10


def _font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


TITLE = _font(38, True)
SUBTITLE = _font(23, True)
LABEL = _font(18, True)
BODY = _font(16)
SMALL = _font(14)
TINY = _font(12)


def _centered(draw, xy, text, font, fill):
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((xy[0] - (box[2] - box[0]) / 2,
               xy[1] - (box[3] - box[1]) / 2), text, font=font, fill=fill)


def _ellipse_point(angle):
    return (
        GANTRY_CENTER[0] + GANTRY_RX * math.cos(angle),
        GANTRY_CENTER[1] + GANTRY_RY * math.sin(angle),
    )


def _detector_polygon(center, angle, half_width=32, half_depth=9):
    tangent = (-math.sin(angle), math.cos(angle))
    normal = (math.cos(angle), math.sin(angle))
    return [
        (center[0] + tangent[0] * half_width + normal[0] * half_depth,
         center[1] + tangent[1] * half_width + normal[1] * half_depth),
        (center[0] - tangent[0] * half_width + normal[0] * half_depth,
         center[1] - tangent[1] * half_width + normal[1] * half_depth),
        (center[0] - tangent[0] * half_width - normal[0] * half_depth,
         center[1] - tangent[1] * half_width - normal[1] * half_depth),
        (center[0] + tangent[0] * half_width - normal[0] * half_depth,
         center[1] + tangent[1] * half_width - normal[1] * half_depth),
    ]


def _draw_waveform(draw, phase):
    x0, y0, x1, y1 = 55, 590, 763, 662
    draw.rounded_rectangle((x0, y0, x1, y1), radius=15, fill=(247, 250, 253, 255),
                           outline=(172, 191, 213, 255), width=2)
    draw.text((x0 + 14, y0 + 8), "呼吸信号", font=LABEL, fill=(41, 79, 121, 255))
    baseline = y0 + 45
    points = []
    for step in range(520):
        x = x0 + 130 + step
        value = math.sin(step / 520 * 6 * math.pi)
        points.append((x, baseline - value * 20))
    draw.line(points, fill=(54, 132, 214, 255), width=3)
    marker_x = x0 + 130 + int((phase / (2 * math.pi)) * 520) % 520
    marker_value = math.sin((marker_x - x0 - 130) / 520 * 6 * math.pi)
    marker_y = baseline - marker_value * 20
    draw.line((marker_x, y0 + 25, marker_x, y1 - 8), fill=(235, 112, 34, 150), width=2)
    draw.ellipse((marker_x - 7, marker_y - 7, marker_x + 7, marker_y + 7),
                 fill=(240, 92, 39, 255), outline=(174, 54, 18, 255), width=1)


def _draw_phase_bins(draw, active_bin, progress):
    x0, y0 = 834, 164
    draw.text((850, 116), "② 呼吸相位分箱", font=SUBTITLE, fill=(47, 92, 145, 255))
    for index in range(PHASE_BINS):
        col, row = index % 5, index // 5
        left = x0 + col * 78
        top = y0 + row * 103
        active = index == active_bin
        fill = (230, 245, 255, 255) if active else (248, 250, 253, 255)
        outline = (33, 138, 221, 255) if active else (179, 193, 210, 255)
        draw.rounded_rectangle((left, top, left + 66, top + 88), radius=11,
                               fill=fill, outline=outline, width=3 if active else 1)
        _centered(draw, (left + 33, top + 14), f"{index * 10}%", SMALL,
                  (26, 104, 174, 255) if active else (91, 104, 120, 255))
        respiratory = math.sin(index / PHASE_BINS * 2 * math.pi)
        lung_top = top + 35 - respiratory * 3
        draw.ellipse((left + 16, lung_top, left + 32, top + 67), fill=(121, 175, 219, 180))
        draw.ellipse((left + 34, lung_top, left + 50, top + 67), fill=(121, 175, 219, 180))
        tumor_y = top + 57 + respiratory * 8
        draw.ellipse((left + 39, tumor_y - 4, left + 47, tumor_y + 4), fill=(225, 73, 55, 255))
        count = max(0, min(4, int(progress * PHASE_BINS * 4 - index * 2)))
        for bar in range(count):
            bx = left + 13 + bar * 11
            draw.rectangle((bx, top + 75, bx + 7, top + 80), fill=(79, 161, 223, 220))


def _draw_reconstruction(draw, active_bin, completion):
    draw.text((850, 382), "③ 分相三维重建", font=SUBTITLE, fill=(47, 92, 145, 255))
    draw.rounded_rectangle((833, 424, 1240, 578), radius=18, fill=(246, 250, 248, 255),
                           outline=(107, 176, 139, 255), width=2)
    for index in range(PHASE_BINS):
        x = 858 + index * 33
        y = 454 - index * 2
        alpha = 95 + index * 10
        draw.polygon([(x, y + 20), (x + 20, y + 10), (x + 33, y + 19),
                      (x + 33, y + 62), (x + 13, y + 72), (x, y + 62)],
                     fill=(90, 155, 202, min(220, alpha)), outline=(45, 101, 151, 210))
    cube_x = 1084
    cube_y = 441
    pulse = math.sin(active_bin / PHASE_BINS * 2 * math.pi)
    draw.polygon([(cube_x, cube_y + 21), (cube_x + 44, cube_y), (cube_x + 85, cube_y + 19),
                  (cube_x + 85, cube_y + 88), (cube_x + 42, cube_y + 110),
                  (cube_x, cube_y + 89)],
                 fill=(92, 164, 207, int(90 + 140 * completion)), outline=(34, 100, 153, 255))
    tumor_y = cube_y + 58 + pulse * 16
    draw.ellipse((cube_x + 48, tumor_y - 7, cube_x + 62, tumor_y + 7),
                 fill=(226, 69, 52, 255))
    _centered(draw, (1036, 556), "10个3D呼吸相位体积", LABEL, (38, 104, 83, 255))


def build_frame(phantom, index, count):
    progress = index / (count - 1)
    gantry_angle = -math.pi / 2 + 2 * math.pi * progress
    breathing_phase = 2 * math.pi * 3 * progress
    normalized_phase = (breathing_phase % (2 * math.pi)) / (2 * math.pi)
    active_bin = int(normalized_phase * PHASE_BINS) % PHASE_BINS
    breath = math.sin(breathing_phase)
    completion = min(1.0, progress * 1.4)

    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (250, 252, 255, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.text((38, 19), "4D CBCT：呼吸相关的动态三维成像", font=TITLE, fill=(22, 49, 82, 255))
    draw.text((41, 68), "4D = 3D体积 + 呼吸时间相位", font=BODY, fill=(79, 95, 116, 255))
    draw.rounded_rectangle((26, 106, 798, 574), radius=25, fill=(255, 255, 255, 255),
                           outline=(160, 182, 207, 255), width=2)
    draw.text((53, 122), "① 慢速连续旋转与投影采集", font=SUBTITLE, fill=(47, 92, 145, 255))
    draw.text((490, 126), "一周旋转覆盖多个呼吸周期", font=SMALL, fill=(207, 91, 35, 255))

    draw.ellipse((GANTRY_CENTER[0] - GANTRY_RX, GANTRY_CENTER[1] - GANTRY_RY,
                  GANTRY_CENTER[0] + GANTRY_RX, GANTRY_CENTER[1] + GANTRY_RY),
                 outline=(190, 200, 214, 220), width=16)
    draw.arc((GANTRY_CENTER[0] - GANTRY_RX - 16, GANTRY_CENTER[1] - GANTRY_RY - 16,
              GANTRY_CENTER[0] + GANTRY_RX + 16, GANTRY_CENTER[1] + GANTRY_RY + 16),
             start=205, end=330, fill=(103, 79, 224, 255), width=5)
    draw.text((218, 520), "慢速机架旋转", font=LABEL, fill=(89, 67, 194, 255))

    phantom_scaled = phantom.copy()
    phantom_scaled.thumbnail((690, 345), Image.Resampling.LANCZOS)
    alpha = phantom_scaled.getchannel("A").point(lambda value: int(value * 0.92))
    phantom_scaled.putalpha(alpha)
    phantom_pos = (55, 247)
    canvas.alpha_composite(phantom_scaled, phantom_pos)
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Breathing overlay centered on the phantom chest window.
    chest_center = (381, 358)
    lung_height = 102 + breath * 12
    draw.ellipse((chest_center[0] - 56, chest_center[1] - lung_height / 2,
                  chest_center[0] - 6, chest_center[1] + lung_height / 2),
                 outline=(47, 151, 212, 160), width=3)
    draw.ellipse((chest_center[0] + 6, chest_center[1] - lung_height / 2,
                  chest_center[0] + 56, chest_center[1] + lung_height / 2),
                 outline=(47, 151, 212, 160), width=3)
    diaphragm_y = chest_center[1] + 50 + breath * 10
    draw.arc((chest_center[0] - 68, diaphragm_y - 20, chest_center[0] + 68,
              diaphragm_y + 28), start=190, end=350, fill=(37, 130, 190, 210), width=4)
    tumor_y = chest_center[1] + 26 + breath * 18
    draw.ellipse((chest_center[0] + 22, tumor_y - 8, chest_center[0] + 38, tumor_y + 8),
                 fill=(226, 69, 51, 255), outline=(150, 40, 32, 255), width=1)

    source = _ellipse_point(gantry_angle)
    detector_angle = gantry_angle + math.pi
    detector = _ellipse_point(detector_angle)
    detector_poly = _detector_polygon(detector, detector_angle)
    beam_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    beam_draw = ImageDraw.Draw(beam_layer, "RGBA")
    beam_draw.polygon([source, detector_poly[0], detector_poly[1]], fill=(255, 187, 56, 62))
    beam_draw.line((source, detector), fill=(242, 139, 27, 165), width=2)
    canvas = Image.alpha_composite(canvas, beam_layer)
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.ellipse((source[0] - 15, source[1] - 15, source[0] + 15, source[1] + 15),
                 fill=(239, 101, 35, 255), outline=(166, 51, 18, 255), width=2)
    _centered(draw, source, "S", TINY, (255, 255, 255, 255))
    draw.polygon(detector_poly, fill=(42, 145, 224, 255), outline=(21, 77, 145, 255))

    projection_x = 688
    projection_y = 226
    draw.rounded_rectangle((projection_x, projection_y, projection_x + 78, projection_y + 98),
                           radius=9, fill=(225, 234, 242, 255), outline=(61, 111, 158, 255), width=2)
    for row in range(8):
        shade = 188 - int(40 * math.sin(row + breathing_phase))
        draw.line((projection_x + 10, projection_y + 14 + row * 9,
                   projection_x + 68, projection_y + 14 + row * 9),
                  fill=(shade, shade, shade, 210), width=4)
    draw.text((665, 333), "连续投影", font=SMALL, fill=(57, 80, 106, 255))

    _draw_waveform(draw, breathing_phase % (2 * math.pi))
    draw.line((768, 625, 818, 625), fill=(126, 91, 215, 255), width=4)
    draw.polygon([(818, 625), (804, 616), (804, 634)], fill=(126, 91, 215, 255))

    _draw_phase_bins(draw, active_bin, progress)
    _draw_reconstruction(draw, active_bin, completion)

    draw.rounded_rectangle((840, 601, 1237, 650), radius=15, fill=(238, 248, 242, 255),
                           outline=(82, 165, 111, 255), width=2)
    _centered(draw, (1038, 625), "输出：随呼吸运动的4D体积序列", LABEL, (37, 113, 72, 255))
    draw.rounded_rectangle((815, 669, 1244, 705), radius=13, fill=(255, 245, 236, 255),
                           outline=(224, 134, 68, 255), width=1)
    _centered(draw, (1029, 687), "仅展示成像与重建，不包含后续放疗步骤", SMALL, (145, 77, 33, 255))
    return canvas.convert("RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phantom", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preview", required=True)
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()

    phantom = Image.open(args.phantom).convert("RGBA")
    frames = [build_frame(phantom, index, args.frames) for index in range(args.frames)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=120,
                   loop=0, disposal=2, optimize=False)

    sample_indices = (0, args.frames // 4, args.frames // 2, 3 * args.frames // 4)
    sheet = Image.new("RGB", (1280, 720), "white")
    for cell, frame_index in enumerate(sample_indices):
        thumbnail = frames[frame_index].resize((640, 360), Image.Resampling.LANCZOS)
        sheet.paste(thumbnail, ((cell % 2) * 640, (cell // 2) * 360))
    sheet.save(args.preview)


if __name__ == "__main__":
    main()
