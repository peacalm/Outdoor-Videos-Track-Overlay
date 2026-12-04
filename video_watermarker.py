#!/usr/bin/env python3
"""
视频/图片轨迹水印模块

负责把轨迹形状、海拔曲线、里程/爬升/时间等信息绘制为水印并叠加到视频或图片上。
所有轨迹相关数据均来自 track_parser.parse_track_file 的解析结果 track_data，
本模块不再做任何轨迹计算。

对外接口:
  - add_video_watermark(input_video, video_time, output_video, track_data)
      为单个视频添加轨迹水印，并保留原视频音频。
  - add_image_watermark(input_image, image_time, output_image, track_data)
      为单个静态图片（jpg/png 等）添加轨迹水印。
  - add_gif_watermark(input_image, image_time, output_video, track_data)
      为动图（GIF）添加轨迹水印并转成视频。
  - process_video(args)
      多进程封装，args 为 (input_video, video_time, output_video, track_data)。
  - process_image(args)
      多进程/串行封装，args 为 (input_image, image_time, output_path, track_data)。
"""

import os
import subprocess
from datetime import timedelta

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageSequence

from motion_photo_to_video import is_motion_photo, extract_motion_photo_video


# CHINESE_FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
# CHINESE_FONT_PATH = "/System/Library/Fonts/STHeiti Light.ttc"
# CHINESE_FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
# CHINESE_FONT_PATH = "/System/Library/Fonts/PingFang Bold.ttc"
# CHINESE_FONT_PATH = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"

# Hiragino Sans GB 是 ttc 字体集合，index=2 是 W6 粗体，且完整支持简繁中文。
CHINESE_FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
CHINESE_FONT_INDEX = 2
# 加载中文字体失败时使用的兜底字体路径
DEFAULT_CHINESE_FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"


# 图片文件扩展名（含动图 GIF）
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.gif')

# 水印尺寸以短边 1080 为基准，其它分辨率按 素材短边/1080 等比缩放，
# 使不同分辨率/长宽比（尤其高分辨率图片）的水印相对大小保持一致。
REF_SHORT_EDGE = 1080


# 找到与给定视频时间最接近的轨迹点索引
def find_closest_track_point_index(video_time, track_times):
    """找到与 video_time 最接近的轨迹点索引"""
    if not track_times:
        raise ValueError("无法获取轨迹时间信息")

    min_diff = float('inf')
    closest_idx = 0

    for i, track_time in enumerate(track_times):
        diff = abs((video_time - track_time).total_seconds())
        if diff < min_diff:
            min_diff = diff
            closest_idx = i

    return closest_idx

def find_next_track_point_index(video_time, track_times, current_idx):
    """找到与 video_time 最接近的下一个轨迹点索引"""
    if not track_times:
        raise ValueError("无法获取轨迹时间信息")
    if current_idx < 0 or current_idx >= len(track_times):
        raise ValueError(f"当前轨迹点索引 {current_idx} 无效，轨迹点数量为 {len(track_times)}")

    # 从当前轨迹点的下一个开始查找
    diff = abs((video_time - track_times[current_idx]).total_seconds())
    idx = current_idx
    while idx + 1 < len(track_times):
        next_diff = abs((video_time - track_times[idx+1]).total_seconds())
        if next_diff < diff:
            diff = next_diff
            idx += 1
        else:
            break

    return idx

# 计算轨迹的边界，用于坐标映射
def calculate_bounds(points):
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    min_lon = min(lons)
    max_lon = max(lons)
    min_lat = min(lats)
    max_lat = max(lats)
    return min_lon, max_lon, min_lat, max_lat


def format_duration(seconds):
    """把秒数格式化为 HH:MM:SS。"""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h >= 24:
        d = h // 24
        h %= 24
        return f"{d}d {h:02d}:{m:02d}:{s:02d}"
    else:
        return f"{h:02d}:{m:02d}:{s:02d}"


def format_pace(pace_min_per_km):
    """将配速（min/km，float）格式化为可视化字符串 M'SS"。

    当配速 <= 0（无有效数据）时返回 "--'--\""。
    处理四舍五入进位：若秒数恰为 60，则向分钟进 1，秒归零。
    """
    if pace_min_per_km > 0:
        pace_m = int(pace_min_per_km)
        pace_s = int(round((pace_min_per_km - pace_m) * 60))
        if pace_s == 60:
            pace_m += 1
            pace_s = 0
        return f"{pace_m}'{pace_s:02d}\""
    else:
        return "--'--\""


def map_coordinate(lon, lat, min_lon, max_lon, min_lat, max_lat, width, height,
                   padding=10, y_scale=1.1, h_align='right', v_align='bottom'):
    """
    将地理坐标映射到屏幕坐标。
    :param lon: 经度
    :param lat: 纬度
    :param min_lon: 轨迹最小经度
    :param max_lon: 轨迹最大经度
    :param min_lat: 轨迹最小纬度
    :param max_lat: 轨迹最大纬度
    :param width: 视频中用于展示轨迹的区域的宽度
    :param height: 视频中用于展示轨迹的区域的高度
    :param padding: 水印与视频中用于展示轨迹的区域边界的间距，单位像素
    :param y_scale: 纬度缩放比例，用于调整纬度在屏幕上的显示比例
    :param h_align: 水平对齐方式，可选 'left'（靠左）、'center'（居中）、'right'（靠右）
    :param v_align: 竖直对齐方式，可选 'top'（靠上）、'center'（居中）、'bottom'（靠下）
    :return: (x, y) 屏幕坐标
    """
    # 计算经纬度范围
    lon_range = max_lon - min_lon
    lat_range = max_lat - min_lat
    lat_range *= y_scale

    # 计算缩放比例，取较小值以确保整个轨迹都能显示
    scale = min((width - 2*padding)/lon_range, (height - 2*padding)/lat_range)

    # 轨迹实际渲染尺寸
    rendered_w = lon_range * scale
    rendered_h = lat_range * scale

    # 水平方向偏移
    remaining_w = width - 2*padding - rendered_w
    if h_align == 'left':
        offset_x = padding
    elif h_align == 'center':
        offset_x = padding + remaining_w / 2
    else:  # right
        offset_x = padding + remaining_w

    # 竖直方向偏移
    remaining_h = height - 2*padding - rendered_h
    if v_align == 'top':
        offset_y = padding
    elif v_align == 'center':
        offset_y = padding + remaining_h / 2
    else:  # bottom
        offset_y = padding + remaining_h

    # 计算屏幕坐标（注意y轴方向相反），y方向应用额外的缩放
    x = offset_x + (lon - min_lon) * scale
    y = offset_y + (max_lat - lat) * y_scale * scale

    return int(x), int(y)


def _get_chinese_text_size(text, font_path, font_size, thickness=0):
    """
    使用 PIL 计算中文字符串的实际尺寸（考虑线条粗细）

    Args:
        text: 文本内容
        font_path: 字体文件路径
        font_size: 字体大小（像素）
        thickness: 线条粗细（像素），与 cv2.putText 的 thickness 参数对应

    Returns:
        (width, height): 文本实际占用的宽度和高度（包含边框外扩）
        baseline: 基线偏移（从顶部到基线的距离）
    """
    # 创建临时图像用于测量
    temp_img = Image.new('RGB', (1, 1))
    draw = ImageDraw.Draw(temp_img)

    # 加载中文字体
    font = ImageFont.truetype(font_path, font_size, index=CHINESE_FONT_INDEX)

    # 获取文本边界框（无边框时的尺寸）
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]

    # 获取基线偏移
    ascent, descent = font.getmetrics()
    baseline = ascent

    # 考虑线条粗细对尺寸的影响
    # 线条会向四周扩展，宽度增加 2*thickness，高度增加 2*thickness
    if thickness > 0:
        width += thickness * 2
        height += thickness * 2
        baseline += thickness  # 基线也会向下偏移

    return (width, height), baseline


def _put_text_with_border(img, text, org, font, font_size, text_color, border_color, thickness):
    """
    支持中文的带边框文字绘制函数
    org: 左下角坐标（与 cv2.putText 保持一致）
    font_size: 字体大小（像素）
    """
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
    draw = ImageDraw.Draw(pil_img)
    try:
        pil_font = ImageFont.truetype(CHINESE_FONT_PATH, int(font_size), index=CHINESE_FONT_INDEX)
    except:
        print(f"加载中文字体失败，使用兜底字体: {DEFAULT_CHINESE_FONT_PATH}")
        pil_font = ImageFont.truetype(DEFAULT_CHINESE_FONT_PATH, int(font_size))

    # 🔧 关键修正：将左下角坐标转换为左上角坐标
    x_bottom, y_bottom = org  # 左下角坐标（基线位置）

    # 获取文本尺寸，用于计算左上角坐标
    # 使用 getbbox() 获取文本边界框（返回 left, top, right, bottom）
    bbox = draw.textbbox((0, 0), text, font=pil_font)
    text_height = bbox[3] - bbox[1]  # 文本总高度（从顶部到底部）

    # 转换为左上角坐标
    # PIL 中，(x, y) 是文本左上角的位置
    # 原左下角坐标 (x_bottom, y_bottom) 对应文本的基线位置
    # 需要减去文本高度才能得到左上角坐标
    x_top = x_bottom
    y_top = y_bottom - text_height

    # 转换颜色格式
    border_color_rgba = (int(border_color[0]), int(border_color[1]), int(border_color[2]), 255)
    text_color_rgba = (int(text_color[0]), int(text_color[1]), int(text_color[2]), 255)

    # 绘制边框（使用转换后的左上角坐标）
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            draw.text((x_top + dx * thickness, y_top + dy * thickness),
                    text, font=pil_font, fill=border_color_rgba)

    # 绘制主体文字
    draw.text((x_top, y_top), text, font=pil_font, fill=text_color_rgba)

    result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGRA)
    img[:] = result


def _draw_watermark_on_frame(frame, track_data, current_time, match_idx, base_point, display_seconds=0):
    """在单帧（BGR ndarray）上绘制全部轨迹水印，原地修改并返回该帧。

    - frame: BGR 图像（视频帧或图片）
    - current_time: 当前帧对应的 UTC 时间
    - match_idx: 当前应显示的轨迹点索引
    - base_point: 视频/图片起始对应的轨迹点（points 中的元素）
    - display_seconds: 相对起始已播放的秒数（静态图片为 0）
    """
    height, width = frame.shape[:2]

    # 按素材短边相对 REF_SHORT_EDGE 等比缩放水印尺寸
    scale = min(width, height) / REF_SHORT_EDGE

    points = track_data["points"]
    track_points = track_data["raw_points"]

    min_lon, max_lon, min_lat, max_lat = calculate_bounds(track_points)

    # 轨迹形状水印宽度（相对素材短边）
    watermark_width = int(450 * scale)
    watermark_height = int(450 * scale)

    right_border_width = int(60 * scale)

    # info1 水印位置和大小（最底下一行：经度、纬度、海拔高度、时间）
    info1_watermark_height = int(40 * scale)
    info1_watermark_width = watermark_width * 2
    info1_watermark_x = width - info1_watermark_width - right_border_width
    info1_watermark_y = height - info1_watermark_height - int(20 * scale)  # 底边界

    info2_watermark_height = int(40 * scale)
    info2_watermark_width = watermark_width * 2
    info2_watermark_x = width - info2_watermark_width - right_border_width
    info2_watermark_y = info1_watermark_y - info2_watermark_height

    info3_watermark_height = int(40 * scale)
    info3_watermark_width = watermark_width * 2
    info3_watermark_x = info2_watermark_x
    info3_watermark_y = info2_watermark_y - info3_watermark_height

    # 海拔高度曲线水印大小和位置（右下角）
    elevation_watermark_width = watermark_width
    elevation_watermark_height = int(150 * scale)
    elevation_watermark_x = width - elevation_watermark_width - right_border_width
    elevation_watermark_y = info3_watermark_y - elevation_watermark_height - int(5 * scale)

    # 轨迹形状水印位置（右下角）
    watermark_x = width - watermark_width - right_border_width  # 右边界，与海拔高度曲线水印对齐
    watermark_y = elevation_watermark_y - watermark_height - int(5 * scale)  # 轨迹水印在海拔高度曲线水印上方

    # 线条粗细 / 标记大小（随缩放）
    line_thick_white = max(1, int(6 * scale))
    line_thick_color = max(1, int(3 * scale))
    marker_radius = max(1, int(8 * scale))
    marker_radius_inner = max(1, int(3 * scale))

    match_point = points[match_idx]
    video_lon, video_lat, elevation = track_points[match_idx]

    distance_km     = match_point["cumulative_distance_km"]  # 当前里程（公里）
    elevation_gain  = match_point["cumulative_ascent_m"]     # 当前爬升（米）
    grade_degree    = match_point["grade_degree"]            # 当前坡度（角度 °）
    pace_min_per_km = match_point["pace_min_per_km"]         # 当前配速 (min/km)
    last_1km_pace_min_per_km = match_point["last_1km_pace_min_per_km"]  # 最近1km配速 (min/km)，不足1km时使用已跑距离的平均配速
    heart_rate      = match_point.get("heart_rate")          # 当前心率（次/分，无数据为 None）

    # 使用base_point的累计用时，加上当前帧时间
    base_cumulative_duration_s = base_point["cumulative_duration_s"]  # 视频开始点累计用时（秒）
    cumulative_duration_s = base_cumulative_duration_s + display_seconds  # 当前累计用时（秒）

    # 创建水印图层
    watermark = np.zeros((watermark_height, watermark_width, 4), dtype=np.uint8)
    watermark[:, :, 3] = 0  # 初始全透明

    # 创建海拔高度曲线水印图层
    elevation_watermark = np.zeros((elevation_watermark_height, elevation_watermark_width, 4), dtype=np.uint8)
    elevation_watermark[:, :, 3] = 0  # 初始全透明

    # 绘制完整轨迹，固定不动，先画白色背景，再画绿色线条
    for i in range(len(track_points) - 1):
        x1, y1 = map_coordinate(
            track_points[i][0], track_points[i][1],
            min_lon, max_lon, min_lat, max_lat,
            watermark_width, watermark_height
        )
        x2, y2 = map_coordinate(
            track_points[i+1][0], track_points[i+1][1],
            min_lon, max_lon, min_lat, max_lat,
            watermark_width, watermark_height
        )
        # 绘制白色背景线条（更粗）
        cv2.line(watermark, (x1, y1), (x2, y2), (255, 255, 255, 200), line_thick_white, lineType=cv2.LINE_AA)
    for i in range(len(track_points) - 1):
        x1, y1 = map_coordinate(
            track_points[i][0], track_points[i][1],
            min_lon, max_lon, min_lat, max_lat,
            watermark_width, watermark_height
        )
        x2, y2 = map_coordinate(
            track_points[i+1][0], track_points[i+1][1],
            min_lon, max_lon, min_lat, max_lat,
            watermark_width, watermark_height
        )
        # 绘制绿色线条（在白色背景上）
        cv2.line(watermark, (x1, y1), (x2, y2), (0, 255, 0, 200), line_thick_color, lineType=cv2.LINE_AA)

    # 绘制视频拍摄位置标记
    cx, cy = map_coordinate(
        video_lon, video_lat,
        min_lon, max_lon, min_lat, max_lat,
        watermark_width, watermark_height
    )
    cv2.circle(watermark, (cx, cy), marker_radius, (0, 0, 255, 200), -1)
    cv2.circle(watermark, (cx, cy), marker_radius_inner, (255, 255, 255, 200), -1)

    # 绘制海拔高度变化曲线
    # 提取所有轨迹点的海拔高度
    elevations = [p[2] for p in track_points]

    # 计算海拔高度的范围
    min_elev = min(elevations)
    max_elev = max(elevations)
    elev_range = max_elev - min_elev if max_elev > min_elev else 1

    # 绘制海拔高度曲线
    padding = max(1, int(10 * scale))
    curve_width = elevation_watermark_width - 2 * padding
    curve_height = elevation_watermark_height - 2 * padding

    # 绘制曲线背景
    cv2.rectangle(elevation_watermark, (padding, padding), (elevation_watermark_width - padding, elevation_watermark_height - padding), (255, 255, 255, 0), -1)

    # 绘制曲线（白色背景，蓝色线条）
    for i in range(len(elevations) - 1):
        # 计算当前点和下一个点的坐标
        x1 = padding + int((i / (len(elevations) - 1)) * curve_width)
        y1 = padding + int((max_elev - elevations[i]) / elev_range * curve_height)
        x2 = padding + int(((i + 1) / (len(elevations) - 1)) * curve_width)
        y2 = padding + int((max_elev - elevations[i + 1]) / elev_range * curve_height)
        cv2.line(elevation_watermark, (x1, y1), (x2, y2), (255, 255, 255, 200), line_thick_white, lineType=cv2.LINE_AA)

    for i in range(len(elevations) - 1):
        # 计算当前点和下一个点的坐标
        x1 = padding + int((i / (len(elevations) - 1)) * curve_width)
        y1 = padding + int((max_elev - elevations[i]) / elev_range * curve_height)
        x2 = padding + int(((i + 1) / (len(elevations) - 1)) * curve_width)
        y2 = padding + int((max_elev - elevations[i + 1]) / elev_range * curve_height)
        cv2.line(elevation_watermark, (x1, y1), (x2, y2), (0, 255, 0, 200), line_thick_color, lineType=cv2.LINE_AA)

    # 标记当前位置在海拔曲线上的点
    assert (0 <= match_idx < len(elevations))
    current_x = padding + int((match_idx / (len(elevations) - 1)) * curve_width)
    current_y = padding + int((max_elev - elevations[match_idx]) / elev_range * curve_height)
    cv2.circle(elevation_watermark, (current_x, current_y), marker_radius, (0, 0, 255, 200), -1)
    cv2.circle(elevation_watermark, (current_x, current_y), marker_radius_inner, (255, 255, 255, 200), -1)

    # 创建 info1 水印图层（经纬度和时间）
    info1_watermark = np.zeros((info1_watermark_height, info1_watermark_width, 4), dtype=np.uint8)
    info1_watermark[:, :, 3] = 0

    # 创建 info2 水印图层（海拔、配速、坡度和心率）
    info2_watermark = np.zeros((info2_watermark_height, info2_watermark_width, 4), dtype=np.uint8)
    info2_watermark[:, :, 3] = 0

    # 创建 info3 水印图层（距离、爬升和用时）
    info3_watermark = np.zeros((info3_watermark_height, info3_watermark_width, 4), dtype=np.uint8)
    info3_watermark[:, :, 3] = 0

    # current_time 是 UTC，转换为北京时间
    current_time_str = (current_time + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")

    # 累计用时，格式化为 HH:MM:SS（超过 24 小时带天数）
    total_sec = int(round(cumulative_duration_s))
    duration_str = format_duration(total_sec)

    # 最近 1km 配速，格式化为 M'SS"（无有效数据时为 --'--"）
    last_1km_pace_str = format_pace(last_1km_pace_min_per_km)

    # 经纬度按东/西经、南/北纬格式化
    if video_lon >= 0:
        lon_str = f"东经{abs(video_lon):.5f}"
    else:
        lon_str = f"西经{abs(video_lon):.5f}"
    if video_lat >= 0:
        lat_str = f"北纬{abs(video_lat):.5f}"
    else:
        lat_str = f"南纬{abs(video_lat):.5f}"

    # info1：经纬度 + 北京时间
    info1_str = f"{lon_str} {lat_str} {current_time_str}"

    # info2：海拔、配速、坡度，有心率数据时追加心率
    info2_str = f"海拔{elevation:.0f}m 配速{last_1km_pace_str}/km 坡度{grade_degree:.0f}°"
    if heart_rate is not None:
        info2_str += f" 心率{heart_rate:.0f}bpm"

    # info3：距离、爬升、用时
    info3_str = f"距离{distance_km:.1f}km 爬升{elevation_gain:.0f}m 用时{duration_str}"

    # 字体大小（随缩放）：REF_SHORT_EDGE 短边 1080 下为 24px
    font_size = int(24 * scale)
    font_thickness = max(1, int(2 * scale))
    text_margin = max(1, int(10 * scale))

    # 计算文本宽度高度，使文字右对齐
    (info1_width, info1_height), _ = _get_chinese_text_size(info1_str, CHINESE_FONT_PATH, font_size, font_thickness)
    info1_x = info1_watermark_width - info1_width - text_margin
    info1_y = (info1_watermark_height + info1_height) // 2
    (info2_width, info2_height), _ = _get_chinese_text_size(info2_str, CHINESE_FONT_PATH, font_size, font_thickness)
    info2_x = info2_watermark_width - info2_width - text_margin
    info2_y = (info2_watermark_height + info2_height) // 2
    (info3_width, info3_height), _ = _get_chinese_text_size(info3_str, CHINESE_FONT_PATH, font_size, font_thickness)
    info3_x = info3_watermark_width - info3_width - text_margin
    info3_y = (info3_watermark_height + info3_height) // 2

    # 绘制距离、爬升和用时（带白色边框）
    _put_text_with_border(
        info3_watermark, info3_str, (info3_x, info3_y),
        cv2.FONT_HERSHEY_SIMPLEX, font_size, (0, 0, 0, 200), (255, 255, 255, 255), font_thickness
    )

    # 绘制海拔、配速、坡度和心率（带白色边框）
    _put_text_with_border(
        info2_watermark, info2_str, (info2_x, info2_y),
        cv2.FONT_HERSHEY_SIMPLEX, font_size, (0, 0, 0, 200), (255, 255, 255, 255), font_thickness
    )

    # 绘制经纬度和时间（带白色边框）
    _put_text_with_border(
        info1_watermark, info1_str, (info1_x, info1_y),
        cv2.FONT_HERSHEY_SIMPLEX, font_size, (0, 0, 0, 255), (255, 255, 255, 255), font_thickness
    )

    # 将轨迹水印叠加到帧上
    for c in range(0, 3):
        frame[watermark_y:watermark_y+watermark_height, watermark_x:watermark_x+watermark_width, c] = \
            frame[watermark_y:watermark_y+watermark_height, watermark_x:watermark_x+watermark_width, c] * \
            (1 - watermark[:, :, 3]/255.0) + \
            watermark[:, :, c] * (watermark[:, :, 3]/255.0)

    # 将海拔、配速、坡度和心率水印叠加到帧上
    for c in range(0, 3):
        frame[info2_watermark_y:info2_watermark_y+info2_watermark_height, info2_watermark_x:info2_watermark_x+info2_watermark_width, c] = \
            frame[info2_watermark_y:info2_watermark_y+info2_watermark_height, info2_watermark_x:info2_watermark_x+info2_watermark_width, c] * \
            (1 - info2_watermark[:, :, 3]/255.0) + \
            info2_watermark[:, :, c] * (info2_watermark[:, :, 3]/255.0)

    # 将距离、爬升和用时水印叠加到帧上
    for c in range(0, 3):
        frame[info3_watermark_y:info3_watermark_y+info3_watermark_height, info3_watermark_x:info3_watermark_x+info3_watermark_width, c] = \
            frame[info3_watermark_y:info3_watermark_y+info3_watermark_height, info3_watermark_x:info3_watermark_x+info3_watermark_width, c] * \
            (1 - info3_watermark[:, :, 3]/255.0) + \
            info3_watermark[:, :, c] * (info3_watermark[:, :, 3]/255.0)

    # 将经纬度和时间水印叠加到帧上
    for c in range(0, 3):
        frame[info1_watermark_y:info1_watermark_y+info1_watermark_height, info1_watermark_x:info1_watermark_x+info1_watermark_width, c] = \
            frame[info1_watermark_y:info1_watermark_y+info1_watermark_height, info1_watermark_x:info1_watermark_x+info1_watermark_width, c] * \
            (1 - info1_watermark[:, :, 3]/255.0) + \
            info1_watermark[:, :, c] * (info1_watermark[:, :, 3]/255.0)

    # 将海拔高度曲线水印叠加到帧上
    for c in range(0, 3):
        frame[elevation_watermark_y:elevation_watermark_y+elevation_watermark_height, elevation_watermark_x:elevation_watermark_x+elevation_watermark_width, c] = \
            frame[elevation_watermark_y:elevation_watermark_y+elevation_watermark_height, elevation_watermark_x:elevation_watermark_x+elevation_watermark_width, c] * \
            (1 - elevation_watermark[:, :, 3]/255.0) + \
            elevation_watermark[:, :, c] * (elevation_watermark[:, :, 3]/255.0)

    return frame


# 为视频添加轨迹水印
def add_video_watermark(input_video, video_time, output_video, track_data):
    # 打开视频
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print(f"无法打开视频: {input_video}")
        return False

    if not video_time:
        print("视频创建时间为空")
        return False

    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)                        # 视频帧率
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))         # 视频宽度
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))       # 视频高度
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 视频总帧数

    # 定义编解码器并创建输出视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    if not track_data:
        print("轨迹数据为空")
        return False

    # 从解析结果中取出所需数据（本模块不做任何轨迹计算）
    points = track_data["points"]
    track_times = track_data["raw_times"]

    # 找到与视频开始时间最接近的轨迹点
    video_base_track_idx = find_closest_track_point_index(video_time, track_times)
    base_point = points[video_base_track_idx]

    match_idx = video_base_track_idx
    update_match_per_second = 3

    # 处理每一帧
    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        video_display_seconds = frame_idx // int(fps)
        video_current_frame_time = video_time + timedelta(seconds=video_display_seconds)

        # 从轨迹点中取出当前帧对应的点
        if frame_idx > 0 and frame_idx % int(fps * update_match_per_second) == 0:
            match_idx = find_next_track_point_index(video_current_frame_time, track_times, match_idx)

        _draw_watermark_on_frame(
            frame, track_data, video_current_frame_time,
            match_idx, base_point, video_display_seconds
        )

        # 写入输出视频
        out.write(frame)

    # 释放资源
    cap.release()
    out.release()

    # 保留原视频的音频
    print("正在合并音频...")
    try:
        # 创建临时文件
        temp_video = output_video + ".temp.mp4"
        os.rename(output_video, temp_video)

        # 使用ffmpeg合并原音频和处理后的视频
        cmd = [
            'ffmpeg', '-i', temp_video,
            '-i', input_video,
            '-c:v', 'copy', '-c:a', 'copy',
            '-map', '0:v:0', '-map', '1:a:0',
            '-shortest', output_video
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0:
            print("音频合并成功")
            # 删除临时文件
            os.remove(temp_video)
        else:
            print(f"音频合并失败: {result.stderr}")
            # 恢复临时文件
            os.rename(temp_video, output_video)
    except Exception as e:
        print(f"处理音频时出错: {e}")

    print(f"处理完成: {output_video}")
    return True


def _load_image_as_bgr(path):
    """使用 Pillow 读取图片并应用 EXIF 方向，返回 BGR ndarray；失败返回 None。"""
    try:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"无法读取图片 {path}: {e}")
        return None


# 为静态图片添加轨迹水印
def add_image_watermark(input_image, image_time, output_image, track_data):
    frame = _load_image_as_bgr(input_image)
    if frame is None:
        return False

    if not image_time:
        print("图片创建时间为空")
        return False

    points = track_data["points"]
    track_times = track_data["raw_times"]

    match_idx = find_closest_track_point_index(image_time, track_times)
    base_point = points[match_idx]

    _draw_watermark_on_frame(frame, track_data, image_time, match_idx, base_point, display_seconds=0)

    cv2.imwrite(output_image, frame)
    print(f"处理完成: {output_image}")
    return True


# 为动图（GIF）添加轨迹水印并转成视频
def add_gif_watermark(input_image, image_time, output_video, track_data):
    # 读取 GIF 所有帧
    try:
        gif = Image.open(input_image)
        frames = []
        durations = []
        for fr in ImageSequence.Iterator(gif):
            fr = fr.convert("RGB")
            frames.append(cv2.cvtColor(np.array(fr), cv2.COLOR_RGB2BGR))
            durations.append(fr.info.get('duration', 100))  # 帧时长，单位 ms
    except Exception as e:
        print(f"无法读取GIF {input_image}: {e}")
        return False

    if not frames:
        print(f"GIF 无有效帧: {input_image}")
        return False

    if not image_time:
        print("动图创建时间为空")
        return False

    # 以平均帧时长计算 fps
    avg_duration_ms = sum(durations) / len(durations)
    fps = 1000.0 / avg_duration_ms if avg_duration_ms > 0 else 10.0

    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    if not out.isOpened():
        print(f"无法创建输出视频: {output_video}")
        return False

    points = track_data["points"]
    track_times = track_data["raw_times"]

    match_idx = find_closest_track_point_index(image_time, track_times)
    base_point = points[match_idx]

    for frame in frames:
        _draw_watermark_on_frame(frame, track_data, image_time, match_idx, base_point, display_seconds=0)
        out.write(frame)

    out.release()
    print(f"处理完成: {output_video}")
    return True


def process_video(args):
    """处理单个视频的函数，用于多进程调用"""
    input_video, video_time, output_video, track_data = args
    video_file = os.path.basename(input_video)
    print(f"\n处理视频: {video_file}")

    try:
        add_video_watermark(input_video, video_time, output_video, track_data)
        return f"成功处理: {video_file}"
    except Exception as e:
        print(f"处理视频 {video_file} 时出错: {e}")
        import traceback
        traceback.print_exc()
        return f"处理失败: {video_file}"


def process_image(args):
    """处理单个图片（静态图或动图），用于多进程/串行调用"""
    input_image, image_time, output_path, track_data = args
    image_file = os.path.basename(input_image)
    ext = os.path.splitext(input_image)[1].lower()
    print(f"\n处理图片: {image_file}")

    try:
        if ext == '.gif':
            ok = add_gif_watermark(input_image, image_time, output_path, track_data)
        elif is_motion_photo(input_image):
            # 动态照片（如小米 MVIMG_xxx.jpg）：先提取内嵌视频，再按视频流程加水印
            tmp_video = output_path + ".motion.mp4"
            if not extract_motion_photo_video(input_image, tmp_video):
                print(f"提取动态照片视频失败: {image_file}")
                return f"处理失败: {image_file}"
            try:
                ok = add_video_watermark(tmp_video, image_time, output_path, track_data)
            finally:
                if os.path.exists(tmp_video):
                    os.remove(tmp_video)
        else:
            ok = add_image_watermark(input_image, image_time, output_path, track_data)
        return f"成功处理: {image_file}" if ok else f"处理失败: {image_file}"
    except Exception as e:
        print(f"处理图片 {image_file} 时出错: {e}")
        import traceback
        traceback.print_exc()
        return f"处理失败: {image_file}"
