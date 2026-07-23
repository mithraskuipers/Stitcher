"""
imaging.py

Minimal image I/O using ONLY the Python standard library (zlib + struct).
No Pillow, no numpy, no OpenCV - nothing that needs "pip install".

Supports:
  - Reading: 8-bit PNG (grayscale / palette / gray+alpha / RGB / RGBA,
    non-interlaced) and uncompressed 24/32-bit BMP.
  - Writing: 8-bit RGB PNG.

Everything is stored internally as flat RGB (3 bytes/pixel), row-major,
top row first - see the Image class below.
"""

from __future__ import annotations

import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class Image:
    """width/height in pixels; data is a flat bytearray of RGB bytes,
    row-major, top row first, len(data) == width * height * 3."""

    __slots__ = ("width", "height", "data")

    def __init__(self, width: int, height: int, data: bytearray):
        self.width = width
        self.height = height
        self.data = data

    # ------------------------------------------------------------ loading --
    @classmethod
    def load(cls, path: str) -> "Image":
        with open(path, "rb") as f:
            raw = f.read()
        ext = path.rsplit(".", 1)[-1].lower()
        if ext == "png" or raw[:8] == PNG_SIGNATURE:
            return cls._load_png(raw)
        if ext == "bmp" or raw[:2] == b"BM":
            return cls._load_bmp(raw)
        raise ValueError(f"Unsupported image format: {path}")

    # ------------------------------------------------------------- saving --
    def save_png(self, path: str) -> None:
        stride = self.width * 3
        raw = bytearray((stride + 1) * self.height)
        pos = 0
        for y in range(self.height):
            raw[pos] = 0  # filter type 0 = None
            pos += 1
            off = y * stride
            raw[pos:pos + stride] = self.data[off:off + stride]
            pos += stride

        compressed = zlib.compress(bytes(raw), 6)
        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)

        out = bytearray(PNG_SIGNATURE)
        out += _png_chunk(b"IHDR", ihdr)
        out += _png_chunk(b"IDAT", compressed)
        out += _png_chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(out)

    # --------------------------------------------------------------- BMP ---
    @classmethod
    def _load_bmp(cls, raw: bytes) -> "Image":
        if raw[0:2] != b"BM":
            raise ValueError("Not a BMP file")

        data_offset = struct.unpack_from("<I", raw, 10)[0]
        header_size = struct.unpack_from("<I", raw, 14)[0]
        width = struct.unpack_from("<i", raw, 18)[0]
        height_raw = struct.unpack_from("<i", raw, 22)[0]
        bpp = struct.unpack_from("<H", raw, 28)[0]
        compression = struct.unpack_from("<I", raw, 30)[0] if header_size >= 40 else 0

        if compression != 0:
            raise ValueError("Only uncompressed BMP files are supported")
        if bpp not in (24, 32):
            raise ValueError(f"Only 24-bit or 32-bit BMP files are supported (got {bpp}-bit)")

        # A positive height means rows are stored bottom-up (the BMP norm);
        # a negative height means top-down. Either way the *source* bytes
        # are simply read in file order, row after row - only where each
        # row lands in the *destination* image differs.
        top_down = height_raw < 0
        height = abs(height_raw)
        bytes_per_pixel = bpp // 8
        row_size = ((width * bytes_per_pixel + 3) // 4) * 4  # rows padded to 4 bytes

        out = bytearray(width * height * 3)
        out_stride = width * 3

        for src_row in range(height):
            src_off = data_offset + src_row * row_size
            row = raw[src_off:src_off + width * bytes_per_pixel]

            dest_row = src_row if top_down else (height - 1 - src_row)
            dest_off = dest_row * out_stride

            out_row = bytearray(out_stride)
            out_row[0::3] = row[2::bytes_per_pixel]  # R
            out_row[1::3] = row[1::bytes_per_pixel]  # G
            out_row[2::3] = row[0::bytes_per_pixel]  # B
            out[dest_off:dest_off + out_stride] = out_row

        return cls(width, height, out)

    # --------------------------------------------------------------- PNG ---
    @classmethod
    def _load_png(cls, raw: bytes) -> "Image":
        if raw[:8] != PNG_SIGNATURE:
            raise ValueError("Not a PNG file")

        pos = 8
        width = height = bit_depth = color_type = interlace = None
        palette = None
        idat = bytearray()

        while pos < len(raw):
            length = struct.unpack_from(">I", raw, pos)[0]
            ctype = raw[pos + 4:pos + 8]
            cdata = raw[pos + 8:pos + 8 + length]
            pos += 8 + length + 4  # skip the trailing CRC

            if ctype == b"IHDR":
                (width, height, bit_depth, color_type,
                 _compression, _filter, interlace) = struct.unpack(">IIBBBBB", cdata)
            elif ctype == b"PLTE":
                palette = cdata
            elif ctype == b"IDAT":
                idat += cdata
            elif ctype == b"IEND":
                break

        if width is None:
            raise ValueError("Malformed PNG: no IHDR chunk")
        if interlace != 0:
            raise ValueError("Interlaced PNG is not supported")

        channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
        if channels is None:
            raise ValueError(f"Unsupported PNG color type: {color_type}")
        # Color types 2/4/6 (truecolor variants) are always 8 or 16-bit per
        # the PNG spec; only grayscale (0) and palette (3) can be sub-byte.
        if bit_depth not in (1, 2, 4, 8) or (bit_depth != 8 and color_type not in (0, 3)):
            raise ValueError(f"Unsupported PNG bit depth {bit_depth} for color type {color_type}")

        bpp_bytes = max(1, (bit_depth * channels) // 8)  # filter unit, PNG spec sec.6
        stride = (width * channels * bit_depth + 7) // 8  # packed bytes per scanline
        raw_scanlines = zlib.decompress(bytes(idat))

        out = bytearray(width * height * 3)
        out_stride = width * 3
        prev_row = bytearray(stride)
        idx = 0

        r_table = g_table = b_table = None
        if color_type == 3:
            r_table, g_table, b_table = _palette_tables(palette)
        gray_table = _gray_scale_table(bit_depth) if (color_type == 0 and bit_depth < 8) else None

        for y in range(height):
            filter_type = raw_scanlines[idx]
            idx += 1
            row = bytearray(raw_scanlines[idx:idx + stride])
            idx += stride
            _unfilter_row(row, prev_row, filter_type, bpp_bytes)

            samples = row if bit_depth == 8 else _unpack_bits(row, bit_depth, width * channels)

            out_off = y * out_stride
            if color_type == 2:  # RGB
                out[out_off:out_off + out_stride] = samples
            elif color_type == 6:  # RGBA -> drop alpha
                out_row = bytearray(out_stride)
                out_row[0::3] = samples[0::4]
                out_row[1::3] = samples[1::4]
                out_row[2::3] = samples[2::4]
                out[out_off:out_off + out_stride] = out_row
            elif color_type == 0:  # grayscale
                gray = bytes(samples).translate(gray_table) if gray_table else samples
                out_row = bytearray(out_stride)
                out_row[0::3] = gray
                out_row[1::3] = gray
                out_row[2::3] = gray
                out[out_off:out_off + out_stride] = out_row
            elif color_type == 4:  # gray + alpha -> drop alpha
                gray = samples[0::2]
                out_row = bytearray(out_stride)
                out_row[0::3] = gray
                out_row[1::3] = gray
                out_row[2::3] = gray
                out[out_off:out_off + out_stride] = out_row
            elif color_type == 3:  # palette
                idx_bytes = bytes(samples)
                out_row = bytearray(out_stride)
                out_row[0::3] = idx_bytes.translate(r_table)
                out_row[1::3] = idx_bytes.translate(g_table)
                out_row[2::3] = idx_bytes.translate(b_table)
                out[out_off:out_off + out_stride] = out_row

            prev_row = row

        return cls(width, height, out)

    # ---------------------------------------------------------- utilities --
    def crop_rows(self, y0: int, y1: int) -> "Image":
        stride = self.width * 3
        return Image(self.width, max(0, y1 - y0), bytearray(self.data[y0 * stride:y1 * stride]))

    def resized_to_width(self, new_width: int) -> "Image":
        if new_width == self.width or self.width == 0:
            return self
        scale = new_width / self.width
        new_height = max(1, round(self.height * scale))

        src = self.data
        src_w = self.width
        src_h = self.height
        out = bytearray(new_width * new_height * 3)

        # Precompute the source column for every destination column once.
        col_map = [min(src_w - 1, int(x / scale)) * 3 for x in range(new_width)]

        for y in range(new_height):
            sy = min(src_h - 1, int(y / scale))
            src_row_off = sy * src_w * 3
            dst_row_off = y * new_width * 3
            for x in range(new_width):
                so = src_row_off + col_map[x]
                do = dst_row_off + x * 3
                out[do] = src[so]
                out[do + 1] = src[so + 1]
                out[do + 2] = src[so + 2]

        return Image(new_width, new_height, out)

    @classmethod
    def vstack(cls, images: list) -> "Image":
        images = [im for im in images if im.height > 0]
        if not images:
            return cls(0, 0, bytearray())
        width = images[0].width
        total_height = sum(im.height for im in images)
        out = bytearray(width * total_height * 3)
        pos = 0
        for im in images:
            n = len(im.data)
            out[pos:pos + n] = im.data
            pos += n
        return cls(width, total_height, out)


# =========================================================== PNG helpers ==

def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + ctype
        + data
        + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
    )


def _unpack_bits(row: bytes, bit_depth: int, count: int) -> bytes:
    """Expand sub-byte PNG samples (bit depth 1/2/4) into one raw sample
    value per output byte (unscaled - callers scale/translate as needed)."""
    samples = bytearray(count)
    per_byte = 8 // bit_depth
    mask = (1 << bit_depth) - 1
    i = 0
    for byte in row:
        for slot in range(per_byte):
            if i >= count:
                break
            shift = 8 - bit_depth * (slot + 1)
            samples[i] = (byte >> shift) & mask
            i += 1
        if i >= count:
            break
    return bytes(samples)


def _gray_scale_table(bit_depth: int) -> bytes:
    """Map an N-bit grayscale sample (0..2^N-1) up to the 0..255 range."""
    max_val = (1 << bit_depth) - 1
    table = bytearray(256)
    for i in range(max_val + 1):
        table[i] = round(i * 255 / max_val)
    return bytes(table)


def _palette_tables(palette: bytes):
    n = len(palette) // 3 if palette else 0
    r = bytearray(256)
    g = bytearray(256)
    b = bytearray(256)
    for i in range(min(n, 256)):
        r[i] = palette[i * 3]
        g[i] = palette[i * 3 + 1]
        b[i] = palette[i * 3 + 2]
    return bytes(r), bytes(g), bytes(b)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_row(row: bytearray, prev: bytearray, filter_type: int, bpp: int) -> None:
    """Reverse PNG's per-scanline filtering in place (PNG spec section 9)."""
    n = len(row)
    if filter_type == 0:  # None
        return
    if filter_type == 1:  # Sub
        for i in range(bpp, n):
            row[i] = (row[i] + row[i - bpp]) & 0xFF
    elif filter_type == 2:  # Up
        for i in range(n):
            row[i] = (row[i] + prev[i]) & 0xFF
    elif filter_type == 3:  # Average
        for i in range(n):
            a = row[i - bpp] if i >= bpp else 0
            row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
    elif filter_type == 4:  # Paeth
        for i in range(n):
            a = row[i - bpp] if i >= bpp else 0
            c = prev[i - bpp] if i >= bpp else 0
            row[i] = (row[i] + _paeth(a, prev[i], c)) & 0xFF
    else:
        raise ValueError(f"Unknown PNG filter type: {filter_type}")
