"""Split screen: two or three cameras side by side, as ordinary layers the editor can still change.

Each camera is scaled to the frame's height, cropped to its share of the width and moved into place with
Premiere's own Motion and Crop settings. A picture with see-through windows on top draws the white
divider with rounded corners.
"""

from __future__ import annotations

MOST = 3                    # more than three side by side is too narrow to use


def gap_of(width: int) -> int:
    return max(4, round(width * 0.006))


def place(width: int, height: int, source: tuple, panel: int, panels: int) -> tuple:
    """(scale %, sideways move in pixels, crop % off each side) for one camera of a split screen."""
    source_w, source_h = source if all(source) else (width, height)
    share = width / panels
    scale = max(height / source_h, share / source_w)
    crop = max(0.0, (1 - share / (source_w * scale)) / 2 * 100)
    return scale * 100, (panel + 0.5) * share - width / 2, crop


def filters(width: int, motion: tuple) -> str:
    scale, move, crop = motion

    def param(key: str, name: str, value: str) -> str:
        return f"<parameter><parameterid>{key}</parameterid><name>{name}</name><value>{value}</value></parameter>"

    def effect(name: str, key: str, category: str, params: str) -> str:
        return (f"<filter><effect><name>{name}</name><effectid>{key}</effectid><effectcategory>{category}</effectcategory>"
                f"<effecttype>motion</effecttype><mediatype>video</mediatype>{params}</effect></filter>")

    cropping = effect("Crop", "crop", "motion", param("left", "left", f"{crop:.3f}") + param("right", "right", f"{crop:.3f}")
                      + param("top", "top", "0") + param("bottom", "bottom", "0"))
    moving = effect("Basic Motion", "basic", "motion", param("scale", "Scale", f"{scale:.3f}")
                    + param("center", "Center", f"<horiz>{move / width:.6f}</horiz><vert>0</vert>"))
    return cropping + moving


def draw_frame(path: str, width: int, height: int, panels: int) -> None:
    """White divider(s) with rounded inner corners, everything else see-through."""
    from PIL import Image, ImageDraw
    big = 3                                                 # drawn larger, then shrunk: smooth edges
    gap, radius = gap_of(width) * big, round(height * 0.045) * big
    w, h = width * big, height * big
    alpha = Image.new("L", (w, h), 255)
    pen = ImageDraw.Draw(alpha)
    share = w / panels
    for i in range(panels):
        left = i * share + (gap / 2 if i else -2 * radius)  # outer corners fall outside the picture
        right = (i + 1) * share - (gap / 2 if i < panels - 1 else -2 * radius)
        pen.rounded_rectangle([left, 0, right - 1, h - 1], radius=radius, fill=0)
    picture = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    picture.putalpha(alpha.resize((width, height), Image.LANCZOS))
    picture.save(path, "PNG")
