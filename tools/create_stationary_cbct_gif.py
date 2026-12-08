"""Create a deterministic animation of idealized stationary multi-source CBCT."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1280, 720
CENTER = (445, 382)
SOURCE_RADIUS = 270
DETECTOR_RADIUS = 238
PAIR_COUNT = 8


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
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


TITLE = _font(40, True)
SUBTITLE = _font(25, True)
LABEL = _font(20, True)
BODY = _font(18)
SMALL = _font(15)
TINY = _font(13)


def _centered(draw: ImageDraw.ImageDraw, xy, text, font, fill):
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((xy[0] - (box[2] - box[0]) / 2,
               xy[1] - (box[3] - box[1]) / 2), text, font=font, fill=fill)


def _point(angle: float, radius: float):
    return (
        CENTER[0] + radius * math.cos(angle),
        CENTER[1] + radius * math.sin(angle),
    )


def _smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def _stage(frame_index: int, frame_count: int):
    phase = frame_index / frame_count
    source = _smoothstep((phase - 0.05) / 0.16) * (1.0 - _smoothstep((phase - 0.70) / 0.18))
    beam = _smoothstep((phase - 0.14) / 0.18) * (1.0 - _smoothstep((phase - 0.76) / 0.16))
    detector = _smoothstep((phase - 0.25) / 0.17) * (1.0 - _smoothstep((phase - 0.83) / 0.12))
    reconstruction = _smoothstep((phase - 0.43) / 0.24)
    return source, beam, detector, reconstruction


def _panel(draw: ImageDraw.ImageDraw, box, title, text, active, color):
    x0, y0, x1, y1 = box
    border = tuple(int(150 + active * (channel - 150)) for channel in color)
    fill = tuple(int(250 + active * (channel - 250) * 0.16) for channel in color)
    draw.rounded_rectangle(box, radius=18, fill=fill, outline=border, width=3)
    draw.ellipse((x0 + 16, y0 + 19, x0 + 38, y0 + 41), fill=border)
    draw.text((x0 + 51, y0 + 12), title, font=LABEL, fill=(30, 42, 58))
    draw.text((x0 + 51, y0 + 45), text, font=SMALL, fill=(70, 80, 94))


def build_frame(subject: Image.Image, index: int, count: int) -> Image.Image:
    source_level, beam_level, detector_level, recon_level = _stage(index, count)
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (250, 252, 255, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw.text((42, 20), "静态多源—多探测器稀疏视角 CBCT", font=TITLE, fill=(17, 38, 67, 255))
    draw.text((44, 72), "k 组固定源—探测器对同步工作示意（k = 8）", font=BODY, fill=(72, 89, 110, 255))
    draw.rounded_rectangle((35, 112, 855, 672), radius=28, fill=(255, 255, 255, 255),
                           outline=(160, 181, 207, 255), width=2)
    draw.ellipse((CENTER[0] - SOURCE_RADIUS, CENTER[1] - SOURCE_RADIUS,
                  CENTER[0] + SOURCE_RADIUS, CENTER[1] + SOURCE_RADIUS),
                 outline=(180, 193, 210, 210), width=2)
    draw.text((63, 128), "固定环形阵列：无机械旋转", font=SUBTITLE, fill=(42, 91, 139, 255))

    beam_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    beam_draw = ImageDraw.Draw(beam_layer, "RGBA")
    for pair in range(PAIR_COUNT):
        angle = -math.pi / 2 + pair * 2 * math.pi / PAIR_COUNT
        source = _point(angle, SOURCE_RADIUS)
        detector = _point(angle + math.pi, DETECTOR_RADIUS)
        tangent = (-math.sin(angle + math.pi), math.cos(angle + math.pi))
        half_width = 32
        d1 = (detector[0] + tangent[0] * half_width, detector[1] + tangent[1] * half_width)
        d2 = (detector[0] - tangent[0] * half_width, detector[1] - tangent[1] * half_width)
        alpha = int(16 + 74 * beam_level)
        beam_draw.polygon([source, d1, d2], fill=(255, 183, 45, alpha))
        beam_draw.line([source, detector], fill=(245, 139, 25, int(45 + 155 * beam_level)), width=2)
    canvas = Image.alpha_composite(canvas, beam_layer)

    subject_size = 230
    subject_scaled = subject.copy()
    subject_scaled.thumbnail((subject_size, subject_size), Image.Resampling.LANCZOS)
    subject_alpha = subject_scaled.getchannel("A").point(lambda value: int(value * 0.78))
    subject_scaled.putalpha(subject_alpha)
    canvas.alpha_composite(subject_scaled, (CENTER[0] - subject_scaled.width // 2,
                                             CENTER[1] - subject_scaled.height // 2))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.ellipse((CENTER[0] - 122, CENTER[1] - 122, CENTER[0] + 122, CENTER[1] + 122),
                 outline=(78, 135, 187, 150), width=2)
    _centered(draw, (CENTER[0], CENTER[1] + 145), "患者 / 成像体模", LABEL, (42, 75, 110, 255))

    for pair in range(PAIR_COUNT):
        angle = -math.pi / 2 + pair * 2 * math.pi / PAIR_COUNT
        source = _point(angle, SOURCE_RADIUS)
        detector = _point(angle + math.pi, DETECTOR_RADIUS)
        tangent = (-math.sin(angle + math.pi), math.cos(angle + math.pi))
        half_width = 30
        normal = (math.cos(angle + math.pi), math.sin(angle + math.pi))

        halo = int(7 + 8 * source_level)
        draw.ellipse((source[0] - halo, source[1] - halo, source[0] + halo, source[1] + halo),
                     fill=(255, 109, 37, int(130 + 125 * source_level)),
                     outline=(184, 55, 18, 255), width=2)
        _centered(draw, (source[0], source[1]), str(pair + 1), TINY, (255, 255, 255, 255))

        p1 = (detector[0] + tangent[0] * half_width + normal[0] * 7,
              detector[1] + tangent[1] * half_width + normal[1] * 7)
        p2 = (detector[0] - tangent[0] * half_width + normal[0] * 7,
              detector[1] - tangent[1] * half_width + normal[1] * 7)
        p3 = (detector[0] - tangent[0] * half_width - normal[0] * 7,
              detector[1] - tangent[1] * half_width - normal[1] * 7)
        p4 = (detector[0] + tangent[0] * half_width - normal[0] * 7,
              detector[1] + tangent[1] * half_width - normal[1] * 7)
        detector_color = (43, int(125 + 85 * detector_level), 235, 255)
        draw.polygon([p1, p2, p3, p4], fill=detector_color, outline=(20, 77, 151, 255))

    draw.rounded_rectangle((675, 145, 830, 188), radius=18,
                           fill=(255, 238, 210, int(160 + 95 * source_level)),
                           outline=(229, 105, 27, 255), width=2)
    _centered(draw, (752, 166), "同步曝光", LABEL, (179, 67, 14, 255))

    _panel(draw, (885, 126, 1245, 216), "① 固定多源阵列", "k 个源位置预先覆盖多个角度", source_level, (235, 108, 38))
    _panel(draw, (885, 230, 1245, 320), "② 同步射线曝光", "所有源同相触发，射线同时穿过目标", beam_level, (242, 164, 44))
    _panel(draw, (885, 334, 1245, 424), "③ 探测器并行采集", "k 个固定探测器同步记录投影", detector_level, (52, 133, 222))
    _panel(draw, (885, 438, 1245, 528), "④ 多视角联合重建", "融合稀疏角度投影，恢复三维体积", recon_level, (54, 164, 102))

    progress_box = (908, 558, 1222, 590)
    draw.rounded_rectangle(progress_box, radius=14, fill=(232, 239, 246, 255))
    progress_width = int((progress_box[2] - progress_box[0] - 8) * recon_level)
    if progress_width:
        draw.rounded_rectangle((progress_box[0] + 4, progress_box[1] + 4,
                                progress_box[0] + 4 + progress_width, progress_box[3] - 4),
                               radius=10, fill=(58, 168, 105, 255))
    _centered(draw, (1065, 612), "无机械旋转 · 高时间分辨率 · 稀疏角度采样", BODY,
              (35, 79, 111, 255))

    draw.rounded_rectangle((60, 617, 829, 653), radius=14, fill=(241, 246, 251, 245),
                           outline=(177, 194, 213, 255), width=1)
    draw.ellipse((78, 628, 94, 644), fill=(243, 91, 36, 255))
    draw.text((101, 625), "X射线源", font=SMALL, fill=(61, 72, 88, 255))
    draw.rectangle((205, 629, 242, 643), fill=(43, 158, 235, 255), outline=(20, 77, 151, 255))
    draw.text((250, 625), "平板探测器", font=SMALL, fill=(61, 72, 88, 255))
    draw.polygon([(384, 636), (420, 627), (420, 645)], fill=(255, 183, 45, 150))
    draw.text((430, 625), "同步锥束", font=SMALL, fill=(61, 72, 88, 255))
    draw.text((545, 625), "示意系统：8组固定源—探测器对", font=SMALL, fill=(61, 72, 88, 255))

    draw.text((48, 683),
              "注：工程系统也可采用分组或高速顺序触发；多源真正同步时需处理交叉散射与投影串扰。",
              font=SMALL, fill=(108, 72, 53, 255))
    return canvas.convert("RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preview", required=True)
    parser.add_argument("--frames", type=int, default=36)
    args = parser.parse_args()

    subject = Image.open(args.subject).convert("RGBA")
    frames = [build_frame(subject, index, args.frames) for index in range(args.frames)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=85,
                   loop=0, disposal=2, optimize=False)

    samples = [frames[i] for i in (0, args.frames // 4, args.frames // 2, 3 * args.frames // 4)]
    thumb_width = 640
    thumb_height = 360
    sheet = Image.new("RGB", (thumb_width * 2, thumb_height * 2), "white")
    for index, sample in enumerate(samples):
        thumb = sample.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        sheet.paste(thumb, ((index % 2) * thumb_width, (index // 2) * thumb_height))
    sheet.save(args.preview)


if __name__ == "__main__":
    main()
