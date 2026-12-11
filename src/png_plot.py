"""Fallback figure writer for the toy illustration on synthetic data.

Used only when matplotlib is not installed. It draws simple line charts into a
grayscale pixel buffer and saves a PNG with the standard library (zlib and
struct). Text uses a tiny built-in 3x5 bitmap font (capital letters only).
"""

import struct
import zlib

W, H = 900, 540

# 3x5 glyphs, rows top to bottom, "1" means ink.
FONT = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111",
    "0": "111101101101111", "1": "010110010010111", "2": "110001010100111",
    "3": "110001010001110", "4": "101101111001001", "5": "111100110001110",
    "6": "011100111101111", "7": "111001010010010", "8": "111101111101111",
    "9": "111101111001110", " ": "000000000000000", ".": "000000000000010",
    "-": "000000111000000", "(": "001010010010001", ")": "100010010010100",
    "=": "000111000111000", "/": "001001010100100", ",": "000000000010100",
}


def text_width(s, scale=2):
    """Pixel width of a string in the bitmap font."""
    return max(0, len(s) * 4 * scale - scale)


class Canvas:
    """A white grayscale image with a few drawing helpers."""

    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.px = bytearray([255]) * (w * h)

    def set(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, v=0, dash=0, width=1):
        """Bresenham line. dash > 0 draws dash-pixel on and off runs."""
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        step = 0
        while True:
            if not dash or (step // dash) % 2 == 0:
                for ox in range(width):
                    for oy in range(width):
                        self.set(x0 + ox, y0 + oy, v)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1

    def rect(self, x, y, w, h, v=0, fill=False):
        if fill:
            for yy in range(y, y + h):
                for xx in range(x, x + w):
                    self.set(xx, yy, v)
        else:
            self.line(x, y, x + w - 1, y, v)
            self.line(x, y + h - 1, x + w - 1, y + h - 1, v)
            self.line(x, y, x, y + h - 1, v)
            self.line(x + w - 1, y, x + w - 1, y + h - 1, v)

    def marker(self, x, y, kind):
        """Filled square, open square, or nothing."""
        if kind == "square":
            self.rect(x - 4, y - 4, 9, 9, 0, fill=True)
        elif kind == "open":
            self.rect(x - 4, y - 4, 9, 9, 255, fill=True)
            self.rect(x - 4, y - 4, 9, 9, 0)
            self.rect(x - 3, y - 3, 7, 7, 0)

    def text(self, x, y, s, scale=2, v=0):
        cx = int(x)
        for ch in s.upper():
            g = FONT.get(ch, FONT[" "])
            for r in range(5):
                for c in range(3):
                    if g[r * 3 + c] == "1":
                        self.rect(cx + c * scale, int(y) + r * scale,
                                  scale, scale, v, fill=True)
            cx += 4 * scale

    def save_png(self, path):
        """Write an 8-bit grayscale PNG."""
        w, h = self.w, self.h
        raw = b"".join(b"\x00" + bytes(self.px[y * w:(y + 1) * w])
                       for y in range(h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
        data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(data)


def draw_figure(path, title, panels):
    """Draw side-by-side panels with y in [0, 1] and categorical x ticks.

    Each panel is a dict with ylabel, xlabel, xticks (list of str) and series
    (list of dicts with label, ys, marker, dash).
    """
    cv = Canvas(W, H)
    cv.text((W - text_width(title)) // 2, 14, title)
    pw, ph, top = 340, 340, 80
    bottom = top + ph
    for i, p in enumerate(panels):
        left = 80 + i * 450
        cv.text(left, top - 22, p["ylabel"])
        cv.line(left, top, left, bottom)
        cv.line(left, bottom, left + pw, bottom)
        for t in range(5):
            yv = t / 4.0
            y = int(bottom - yv * ph)
            cv.line(left - 5, y, left, y)
            if t % 2 == 0:
                lab = "%.1f" % yv
                cv.text(left - 10 - text_width(lab), y - 5, lab)
        n = len(p["xticks"])
        xs = [left + int((j + 0.5) * pw / n) for j in range(n)]
        for x, lab in zip(xs, p["xticks"]):
            cv.line(x, bottom, x, bottom + 5)
            cv.text(x - text_width(lab) // 2, bottom + 10, lab)
        cv.text(left + (pw - text_width(p["xlabel"])) // 2, bottom + 30, p["xlabel"])
        for s_i, s in enumerate(p["series"]):
            pts = [(x, int(bottom - max(0.0, min(1.0, v)) * ph))
                   for x, v in zip(xs, s["ys"])]
            for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
                cv.line(xa, ya, xb, yb, dash=s.get("dash", 0), width=2)
            for x, y in pts:
                cv.marker(x, y, s.get("marker"))
            ly = bottom + 52 + 16 * s_i
            cv.line(left, ly + 4, left + 30, ly + 4, dash=s.get("dash", 0), width=2)
            cv.marker(left + 15, ly + 4, s.get("marker"))
            cv.text(left + 40, ly, s["label"])
    cv.save_png(path)
