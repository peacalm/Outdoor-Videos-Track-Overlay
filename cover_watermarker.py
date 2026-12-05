#!/usr/bin/env python3
"""
封面水印模块

把整条轨迹的形状和本次运动的 summary 数据（总距离、爬升、用时、平均配速、
平均速度、最高海拔、心率等）居中叠加到图片或视频上，用作素材封面。
该水印与素材的拍摄时间无关，不含任何随时间变化的信息。

对外接口:
  - draw_cover(frame, track_data)
      在单帧（BGR ndarray）上居中绘制封面水印，原地修改。
  - add_cover_to_image(input_image, output_image, track_data)
      为静态图片添加封面水印。
  - add_cover_to_video(input_video, output_video, track_data)
      为视频逐帧添加封面水印，并保留原视频音频。

命令行用法:
  python3 cover_watermarker.py -i input_dir -o output_dir -t track.fit
      为目录中的图片/视频生成封面水印，未指定 -t 时自动在输入目录查找轨迹文件。
"""

import argparse
import os
import subprocess

import cv2
import numpy as np
from PIL import ImageColor

from motion_photo_to_video import extract_motion_photo_video, is_motion_photo
from track_parser import parse_track_file
from video_watermarker import (
    CHINESE_FONT_PATH,
    REF_SHORT_EDGE,
    _get_chinese_text_size,
    _load_image_as_bgr,
    _put_text_with_border,
    calculate_bounds,
    format_pace,
    format_duration,
    map_coordinate,
)


VIDEO_EXTS = ('.mp4',)
IMAGE_EXTS = ('.jpg', '.jpeg', '.png')

# ---------------- 封面排版参数（可自行调节） ----------------
TRACK_SIZE_RATIO = 0.6        # 轨迹区域边长 / 素材短边
TRACK_LINE_WIDTH_PX = 6       # 轨迹主线宽度（REF_SHORT_EDGE 短边下的像素值）
TRACK_BORDER_WIDTH_PX = 12    # 轨迹描边宽度（REF_SHORT_EDGE 短边下的像素值）
TITLE_MAX_WIDTH_RATIO = 0.8   # 标题最大宽度 / 素材宽度
TITLE_MAX_FONT_PX = 150       # 标题最大字号（REF_SHORT_EDGE 短边下的像素值）
TITLE_MIN_FONT_PX = 40        # 标题最小字号（REF_SHORT_EDGE 短边下的像素值）
TITLE_FONT_THICKNESS_PX = 9   # 标题文字描边粗细（REF_SHORT_EDGE 短边下的像素值）
SUMMARY_MAX_WIDTH_RATIO = 0.9  # 运动数据行最大宽度 / 素材宽度
SUMMARY_FONT_PX = 36          # 运动数据行字号（REF_SHORT_EDGE 短边下的像素值）
SUMMARY_MIN_FONT_PX = 9       # 运动数据行最小字号（REF_SHORT_EDGE 短边下的像素值）
SUMMARY_FONT_THICKNESS_PX = 4  # 运动数据行文字描边粗细（REF_SHORT_EDGE 短边下的像素值）

# ---------------- 文字颜色参数（可自行调节） ----------------
# 支持颜色名（如 'black' / 'red' / 'white'）、十六进制（如 '#ff0000'）、
# 'rgb(255, 0, 0)' 等 Pillow 支持的写法，也可直接写 (R, G, B, A) 四元组
# print(ImageColor.colormap.keys())  # 可查看所有支持的颜色名
# 标题颜色
TITLE_TEXT_COLOR = 'white'        # 标题字体颜色
TITLE_BORDER_COLOR = 'red'      # 标题字体边框颜色
# 运动数据行颜色
SUMMARY_TEXT_COLOR = 'black'      # 数据行字体颜色
SUMMARY_BORDER_COLOR = 'white'    # 数据行字体边框颜色
# 轨迹颜色
TRACK_LINE_COLOR = 'lime'         # 轨迹主线颜色
TRACK_BORDER_COLOR = 'white'      # 轨迹描边颜色


def _to_rgba(color):
    """把颜色统一转换为 _put_text_with_border 需要的 RGBA 四元组。

    字符串交给 Pillow 解析，支持常见颜色名（如 'red'）、'#RRGGBB'、
    'rgb(255, 0, 0)' 等；传入元组时视为已经是 (R, G, B, A)。
    """
    if isinstance(color, str):
        return ImageColor.getcolor(color, 'RGBA')
    return tuple(color)


def _to_bgra(color):
    """把颜色转换为 OpenCV 绘制需要的 BGRA 四元组。"""
    r, g, b, a = _to_rgba(color)
    return (b, g, r, a)


def _summary_lines(summary):
    """把 summary 数据组装成若干行展示文本。"""
    lines = [
        f"总距离 {summary['total_distance_km']:.2f} km   "
        f"爬升 {summary['total_ascent_m']:.0f} m   "
        f"用时 {format_duration(summary['total_duration_s'])}",
        f"平均配速 {format_pace(summary['avg_pace_min_per_km'])}/km   "
        f"平均速度 {summary['avg_speed_km_per_h']:.1f} km/h   "
        f"最高海拔 {summary['max_elevation_m']:.0f} m",
    ]
    if summary.get('avg_heart_rate', 0) > 0:
        lines.append(
            f"平均心率 {summary['avg_heart_rate']:.0f} bpm   "
            f"最高心率 {summary['max_heart_rate']:.0f} bpm"
        )
    return lines


def _normalize_title(title):
    """把标题参数统一为非空行列表；支持字符串（可含换行）或字符串列表。"""
    if not title:
        return []
    parts = title if isinstance(title, (list, tuple)) else [title]
    lines = []
    for part in parts:
        lines.extend(line.strip() for line in str(part).splitlines() if line.strip())
    return lines


def _measure_text(text, font_size, font_thickness):
    """返回文本在给定像素字号下的 (宽, 高)。"""
    (width, height), _ = _get_chinese_text_size(
        text, CHINESE_FONT_PATH, int(font_size), font_thickness
    )
    return width, height


def _fit_font_size(texts, max_width, max_font_size, min_font_size, font_thickness):
    """在 [min_font_size, max_font_size] 内二分查找不超过 max_width 的最大像素字号。

    等价于 CSS 的 clamp()/min() 思路：短文本用最大字号，长文本自动缩小到刚好不超宽。
    """
    def widest(size):
        return max(_measure_text(t, size, font_thickness)[0] for t in texts)

    if widest(max_font_size) <= max_width:
        return max_font_size
    lo, hi = min_font_size, max_font_size
    for _ in range(12):
        mid = (lo + hi) / 2
        if widest(mid) <= max_width:
            lo = mid
        else:
            hi = mid
    return lo


def _draw_track_shape(frame, track_data, track_x, track_y, track_size, scale):
    """把整条轨迹绘制到居中的透明图层上，再以 alpha 混合叠加到 frame。"""
    track_points = track_data["raw_points"]
    if len(track_points) < 2:
        return

    min_lon, max_lon, min_lat, max_lat = calculate_bounds(track_points)
    # 经纬度范围退化时无法映射，直接跳过轨迹绘制
    if max_lon <= min_lon and max_lat <= min_lat:
        return

    # 轨迹距离绘图区域边界的内边距
    padding = max(2, int(10 * scale))
    layer = np.zeros((track_size, track_size, 4), dtype=np.uint8)

    # 轨迹线条粗细与颜色，见模块顶部 TRACK_*_WIDTH_PX / TRACK_*_COLOR
    thick_border = max(2, int(TRACK_BORDER_WIDTH_PX * scale))
    thick_line = max(1, int(TRACK_LINE_WIDTH_PX * scale))
    track_line_color = _to_bgra(TRACK_LINE_COLOR)
    track_border_color = _to_bgra(TRACK_BORDER_COLOR)

    # 先画描边，再画主体轨迹，与视频水印风格保持一致
    for line_thick, color in ((thick_border, track_border_color),
                              (thick_line, track_line_color)):
        for i in range(len(track_points) - 1):
            x1, y1 = map_coordinate(
                track_points[i][0], track_points[i][1],
                min_lon, max_lon, min_lat, max_lat,
                track_size, track_size, padding=padding,
                h_align='center', v_align='center'
            )
            x2, y2 = map_coordinate(
                track_points[i + 1][0], track_points[i + 1][1],
                min_lon, max_lon, min_lat, max_lat,
                track_size, track_size, padding=padding,
                h_align='center', v_align='center'
            )
            cv2.line(layer, (x1, y1), (x2, y2), color, line_thick, lineType=cv2.LINE_AA)

    roi = frame[track_y:track_y + track_size, track_x:track_x + track_size]
    alpha = layer[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = (roi.astype(np.float32) * (1 - alpha)
              + layer[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)


def draw_cover(frame, track_data, title=None):
    """在单帧（BGR ndarray）正中间绘制整条轨迹形状和 summary 数据，原地修改。

    title 非空时，会在轨迹形状与具体运动数据之间用大字号显示这行标题。
    """
    height, width = frame.shape[:2]
    short = min(width, height)
    scale = short / REF_SHORT_EDGE

    # ---------------- 可调参数（均以素材短边为基准等比缩放） ----------------
    # 轨迹形状区域的边长占素材短边的比例，见模块顶部 TRACK_SIZE_RATIO
    track_size = int(short * TRACK_SIZE_RATIO)
    # 轨迹与下方内容之间的垂直间距
    gap = int(10 * scale)
    # 标题与轨迹形状、数据行之间的间距（仅在传入标题时生效）
    title_gap = int(100 * scale)
    # 多行文字之间的行间距
    line_gap = int(14 * scale)
    # 数据行文字描边（白色边框）的粗细，见模块顶部 SUMMARY_FONT_THICKNESS_PX
    font_thickness = max(1, int(SUMMARY_FONT_THICKNESS_PX * scale))
    # 标题文字描边（白色边框）的粗细，见模块顶部 TITLE_FONT_THICKNESS_PX
    title_font_thickness = max(1, int(TITLE_FONT_THICKNESS_PX * scale))

    title_text_color = _to_rgba(TITLE_TEXT_COLOR)
    title_border_color = _to_rgba(TITLE_BORDER_COLOR)
    summary_text_color = _to_rgba(SUMMARY_TEXT_COLOR)
    summary_border_color = _to_rgba(SUMMARY_BORDER_COLOR)

    lines = _summary_lines(track_data["summary"])
    # 数据行字号自适应：上限 SUMMARY_FONT_PX、下限 SUMMARY_MIN_FONT_PX，
    # 若最长一行超过素材宽度的 SUMMARY_MAX_WIDTH_RATIO 会自动缩小
    font_size = _fit_font_size(
        lines, int(width * SUMMARY_MAX_WIDTH_RATIO),
        SUMMARY_FONT_PX * scale, SUMMARY_MIN_FONT_PX * scale, font_thickness
    )
    metrics = [_measure_text(t, font_size, font_thickness) for t in lines]
    text_block_h = sum(h for _, h in metrics) + line_gap * (len(lines) - 1)

    # 标题支持多行：字符串按换行拆分，也接受字符串列表
    # 字号自适应：在 [TITLE_MIN_FONT_PX, TITLE_MAX_FONT_PX] * scale 区间内，
    # 二分查找最宽一行不超过 TITLE_MAX_WIDTH_RATIO * 素材宽度的最大字号
    title_lines = _normalize_title(title)
    title_font_size = 0
    title_metrics = []
    title_block_h = 0
    if title_lines:
        title_font_size = _fit_font_size(
            title_lines, int(width * TITLE_MAX_WIDTH_RATIO),
            TITLE_MAX_FONT_PX * scale,
            TITLE_MIN_FONT_PX * scale,
            title_font_thickness
        )
        title_metrics = [_measure_text(t, title_font_size, title_font_thickness) for t in title_lines]
        title_block_h = sum(h for _, h in title_metrics) + line_gap * (len(title_lines) - 1)

    block_h = track_size + gap + title_block_h + (title_gap if title_lines else 0) + text_block_h
    start_y = max(0, (height - block_h) // 2)
    track_x = max(0, (width - track_size) // 2)
    track_y = start_y

    _draw_track_shape(frame, track_data, track_x, track_y, track_size, scale)

    # 文字先画到 BGRA 副本上（_put_text_with_border 需要 4 通道），再写回 BGR
    bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    text_y = track_y + track_size + gap
    # 大标题：位于轨迹形状与具体运动数据之间，支持多行
    for i, (text, (text_w, text_h)) in enumerate(zip(title_lines, title_metrics)):
        if i > 0:
            text_y += line_gap
        text_x = max(0, (width - text_w) // 2)
        _put_text_with_border(
            bgra, text, (text_x, text_y + text_h),
            cv2.FONT_HERSHEY_SIMPLEX, title_font_size,
            title_text_color, title_border_color, title_font_thickness
        )
        text_y += text_h
    if title_lines:
        text_y += title_gap
    for text, (text_w, text_h) in zip(lines, metrics):
        text_x = max(0, (width - text_w) // 2)
        _put_text_with_border(
            bgra, text, (text_x, text_y + text_h),
            cv2.FONT_HERSHEY_SIMPLEX, font_size,
            summary_text_color, summary_border_color, font_thickness
        )
        text_y += text_h + line_gap
    frame[:] = bgra[:, :, :3]


def _merge_audio(input_video, output_video):
    """把原视频音频合并回处理后的视频；无音频流时保留无音频视频。"""
    temp_video = output_video + ".temp.mp4"
    try:
        os.rename(output_video, temp_video)
        cmd = [
            'ffmpeg', '-y', '-i', temp_video, '-i', input_video,
            '-c:v', 'copy', '-c:a', 'copy',
            '-map', '0:v:0', '-map', '1:a:0?',
            '-shortest', output_video,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            os.remove(temp_video)
        else:
            print(f"音频合并失败，保留无音频视频: {result.stderr.strip()[-200:]}")
            os.rename(temp_video, output_video)
    except Exception as e:
        print(f"处理音频时出错: {e}")
        if os.path.exists(temp_video) and not os.path.exists(output_video):
            os.rename(temp_video, output_video)


def add_cover_to_video(input_video, output_video, track_data, title=None):
    """为视频逐帧添加居中封面水印，并保留原音频。"""
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            draw_cover(frame, track_data, title)
            out.write(frame)
    finally:
        cap.release()
        out.release()

    _merge_audio(input_video, output_video)
    return True


def add_cover_to_image(input_image, output_image, track_data, title=None):
    """为静态图片添加居中封面水印。"""
    frame = _load_image_as_bgr(input_image)
    if frame is None:
        return False
    draw_cover(frame, track_data, title)
    return cv2.imwrite(output_image, frame)


def _find_track_file(input_dir):
    """在目录中按 .fit > .gpx > .kml 优先级查找轨迹文件。"""
    for ext in ('.fit', '.gpx', '.kml'):
        for f in sorted(os.listdir(input_dir)):
            if f.lower().endswith(ext):
                return os.path.join(input_dir, f)
    return None


def main():
    parser = argparse.ArgumentParser(
        description="为图片/视频居中叠加整条轨迹形状与运动数据摘要，生成封面水印"
    )
    parser.add_argument(
        "-i", "--input-dir", default="input",
        help="输入文件夹名字（包含轨迹文件和图片/视频），默认: input",
    )
    parser.add_argument(
        "-o", "--output-dir", default="output",
        help="输出文件夹名字，默认: output",
    )
    parser.add_argument(
        "-t", "--track-file", default=None,
        help="指定轨迹文件路径（.kml/.gpx/.fit），不指定则自动在输入目录查找",
    )
    parser.add_argument(
        "--title", nargs='+', default=None,
        help="可选的封面大标题，支持多行：用空格分隔多个参数，每个参数为一行；"
             "单个参数内也可用换行符分行，例如--title $'2026 北京赏秋徒步\n香山银杏大道'",
    )
    parser.add_argument(
        "--motion-photo-to-video", action=argparse.BooleanOptionalAction, default=True,
        help="动态照片（如小米 MVIMG_xxx.jpg）是否转成视频并添加水印，默认: 开启；"
             "使用 --no-motion-photo-to-video 关闭，关闭时按静态图片处理",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"输入目录不存在: {args.input_dir}")
        return

    track_file = args.track_file or _find_track_file(args.input_dir)
    if not track_file:
        print(f"未找到轨迹文件（支持 .kml / .gpx / .fit）, input_dir: {args.input_dir}")
        return

    print(f"使用轨迹文件: {track_file}")
    track_data = parse_track_file(track_file)
    if not track_data.get("raw_points"):
        print("轨迹点为空，无法生成封面")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    success = 0
    failed = 0
    for f in sorted(os.listdir(args.input_dir)):
        input_path = os.path.join(args.input_dir, f)
        if not os.path.isfile(input_path):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext not in VIDEO_EXTS + IMAGE_EXTS:
            continue

        base = os.path.splitext(f)[0]
        motion_photo_to_video = (
            ext in IMAGE_EXTS
            and args.motion_photo_to_video
            and is_motion_photo(input_path)
        )
        # 动态照片转成视频后以 mp4 输出
        output_ext = '.mp4' if motion_photo_to_video else ext
        output_path = os.path.join(args.output_dir, "cover_" + base + output_ext)
        print(f"生成封面: {f} -> {os.path.basename(output_path)}")
        try:
            if ext in VIDEO_EXTS:
                add_cover_to_video(input_path, output_path, track_data, args.title)
            elif motion_photo_to_video:
                tmp_video = output_path + ".motion.mp4"
                if not extract_motion_photo_video(input_path, tmp_video):
                    raise RuntimeError("提取动态照片内嵌视频失败")
                try:
                    add_cover_to_video(tmp_video, output_path, track_data, args.title)
                finally:
                    if os.path.exists(tmp_video):
                        os.remove(tmp_video)
            else:
                if not add_cover_to_image(input_path, output_path, track_data, args.title):
                    raise RuntimeError("图片写入失败")
            success += 1
        except Exception as e:
            failed += 1
            print(f"  处理失败: {e}")

    print(f"完成: 成功 {success} 个, 失败 {failed} 个")


if __name__ == "__main__":
    main()
