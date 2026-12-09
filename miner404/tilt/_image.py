"""Lightweight RGB image container, pure-Python PNG codec, and optional PIL/numpy interop.

Designed to run with zero third-party dependencies on Python 3 while
seamlessly accepting Pillow Images and NumPy arrays when those libraries are
installed in the host environment.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
import struct
from typing import Any, Union
import zlib


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_PNG_SIDE = 8192  # untrusted photos; real R9 photos are <= 1024 px


@dataclass(frozen=True)
class RGBImage:
    """Packed row-major 8-bit RGB image (3 bytes per pixel)."""

    width: int
    height: int
    data: bytes

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Image dimensions must be positive, got {self.width}x{self.height}")
        expected = self.width * self.height * 3
        if len(self.data) != expected:
            raise ValueError(f"Expected {expected} RGB bytes, got {len(self.data)}")

    def luma_bytes(self) -> bytes:
        """Compute Rec.601 grayscale luminance (0..255) as packed single-byte buffer."""
        raw = self.data
        n_px = self.width * self.height
        out = bytearray(n_px)
        idx = 0
        for p in range(n_px):
            out[p] = (77 * raw[idx] + 150 * raw[idx + 1] + 29 * raw[idx + 2] + 128) >> 8
            idx += 3
        return bytes(out)


ImageLike = Union[RGBImage, str, os.PathLike, bytes, bytearray, memoryview, Any]


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(raw: bytes, width: int, height: int, bpp: int) -> bytearray:
    """Reconstruct PNG scanlines for filter types 0..4 (8-bit non-interlaced)."""
    stride = width * bpp
    expected = height * (stride + 1)
    if len(raw) < expected:
        raise ValueError(f"Truncated PNG IDAT stream: expected {expected} bytes, got {len(raw)}")

    out = bytearray(height * stride)
    prev = bytes(stride)
    pos = 0
    out_pos = 0

    for _ in range(height):
        ftype = raw[pos]
        pos += 1
        row = bytearray(raw[pos : pos + stride])
        pos += stride

        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(bpp):
                row[i] = (row[i] + (prev[i] >> 1)) & 0xFF
            for i in range(bpp, stride):
                row[i] = (row[i] + ((row[i - bpp] + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(bpp):
                row[i] = (row[i] + prev[i]) & 0xFF
            for i in range(bpp, stride):
                a = row[i - bpp]
                b = prev[i]
                c = prev[i - bpp]
                p = a + b - c
                pa = p - a
                if pa < 0:
                    pa = -pa
                pb = p - b
                if pb < 0:
                    pb = -pb
                pc = p - c
                if pc < 0:
                    pc = -pc
                if pa <= pb and pa <= pc:
                    pred = a
                elif pb <= pc:
                    pred = b
                else:
                    pred = c
                row[i] = (row[i] + pred) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type: {ftype}")

        out[out_pos : out_pos + stride] = row
        prev = row
        out_pos += stride

    return out


def decode_png(raw: bytes) -> RGBImage:
    """Decode an 8-bit non-interlaced PNG image into packed RGB bytes.

    Supports color types 0 (L), 2 (RGB), 3 (palette), 4 (LA), and 6 (RGBA).
    Transparent pixels are alpha-composited onto a white (255, 255, 255) canvas.
    """
    buf = memoryview(raw)
    if len(buf) < 33 or bytes(buf[:8]) != PNG_SIGNATURE:
        raise ValueError("Input is not a valid PNG byte stream")

    width = height = bit_depth = color_type = interlace = 0
    saw_ihdr = False
    palette: bytes | None = None
    trns: bytes | None = None
    idat_parts: list[bytes] = []

    offset = 8
    total = len(buf)
    while offset + 12 <= total:
        length = struct.unpack(">I", buf[offset : offset + 4])[0]
        ctype = bytes(buf[offset + 4 : offset + 8])
        data_start = offset + 8
        data_end = data_start + length
        if data_end + 4 > total:
            raise ValueError(f"Truncated PNG chunk {ctype!r}")
        cdata = bytes(buf[data_start:data_end])
        offset = data_end + 4

        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", cdata
            )
            if comp != 0 or filt != 0:
                raise ValueError(f"Unsupported PNG compression/filter method: {comp}/{filt}")
            if interlace != 0:
                raise ValueError("Interlaced PNG decoding is not supported without Pillow")
            if bit_depth != 8:
                raise ValueError(f"Only 8-bit PNG is supported without Pillow, got {bit_depth}-bit")
            saw_ihdr = True
        elif ctype == b"PLTE":
            palette = cdata
        elif ctype == b"tRNS":
            trns = cdata
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break

    if not saw_ihdr or not idat_parts:
        raise ValueError("PNG missing required IHDR or IDAT chunks")

    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"Unsupported PNG color type: {color_type}")
    bpp = bpp_map[color_type]
    if not (0 < width <= MAX_PNG_SIDE and 0 < height <= MAX_PNG_SIDE):  # bound memory first
        raise ValueError(f"PNG size {width}x{height} outside 1..{MAX_PNG_SIDE} px")

    # never inflate past the image (no zlib bomb); a short stream fails in _unfilter_scanlines
    decompressed = zlib.decompressobj().decompress(b"".join(idat_parts), height * (width * bpp + 1))
    pixels = _unfilter_scanlines(decompressed, width, height, bpp)

    if color_type == 2:
        return RGBImage(width=width, height=height, data=bytes(pixels))

    n_px = width * height
    rgb = bytearray(n_px * 3)

    if color_type == 0:
        out_i = 0
        for p in range(n_px):
            v = pixels[p]
            rgb[out_i] = v
            rgb[out_i + 1] = v
            rgb[out_i + 2] = v
            out_i += 3
    elif color_type == 4:
        in_i = 0
        out_i = 0
        for _ in range(n_px):
            v = pixels[in_i]
            a = pixels[in_i + 1]
            c = (v * a + 255 * (255 - a) + 127) // 255
            rgb[out_i] = c
            rgb[out_i + 1] = c
            rgb[out_i + 2] = c
            in_i += 2
            out_i += 3
    elif color_type == 6:
        in_i = 0
        out_i = 0
        for _ in range(n_px):
            r = pixels[in_i]
            g = pixels[in_i + 1]
            b = pixels[in_i + 2]
            a = pixels[in_i + 3]
            if a == 255:
                rgb[out_i] = r
                rgb[out_i + 1] = g
                rgb[out_i + 2] = b
            elif a == 0:
                rgb[out_i] = 255
                rgb[out_i + 1] = 255
                rgb[out_i + 2] = 255
            else:
                inv = 255 - a
                rgb[out_i] = (r * a + 255 * inv + 127) // 255
                rgb[out_i + 1] = (g * a + 255 * inv + 127) // 255
                rgb[out_i + 2] = (b * a + 255 * inv + 127) // 255
            in_i += 4
            out_i += 3
    elif color_type == 3:
        if palette is None:
            raise ValueError("Indexed PNG missing PLTE chunk")
        out_i = 0
        for p in range(n_px):
            idx = pixels[p]
            base = idx * 3
            r, g, b = palette[base], palette[base + 1], palette[base + 2]
            if trns is not None and idx < len(trns):
                a = trns[idx]
                inv = 255 - a
                r = (r * a + 255 * inv + 127) // 255
                g = (g * a + 255 * inv + 127) // 255
                b = (b * a + 255 * inv + 127) // 255
            rgb[out_i] = r
            rgb[out_i + 1] = g
            rgb[out_i + 2] = b
            out_i += 3

    return RGBImage(width=width, height=height, data=bytes(rgb))


def encode_png(img: RGBImage) -> bytes:
    """Encode an RGBImage to an 8-bit RGB PNG byte string (pure Python)."""

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype)
        crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, 2, 0, 0, 0)
    stride = img.width * 3
    rows = bytearray((stride + 1) * img.height)
    raw = img.data
    dst = 0
    src = 0
    for _ in range(img.height):
        rows[dst] = 0
        rows[dst + 1 : dst + 1 + stride] = raw[src : src + stride]
        dst += stride + 1
        src += stride
    idat = zlib.compress(bytes(rows), level=6)
    return PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _try_load_with_pil(raw: bytes) -> RGBImage | None:
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return None
    with Image.open(io.BytesIO(raw)) as im:  # lazy: only the header is read here
        if max(im.size) > MAX_PNG_SIDE:  # refuse before Pillow decodes the pixels
            raise ValueError(f"image size {im.size} over {MAX_PNG_SIDE} px")
        return _from_pil_image(im)


def _from_pil_image(im: Any) -> RGBImage:
    mode = getattr(im, "mode", "RGB")
    if mode in ("RGBA", "LA") or (mode == "P" and "transparency" in getattr(im, "info", {})):
        rgba = im.convert("RGBA")
        w, h = rgba.size
        raw = rgba.tobytes()
        out = bytearray(w * h * 3)
        in_i = 0
        out_i = 0
        for _ in range(w * h):
            a = raw[in_i + 3]
            if a == 255:
                out[out_i] = raw[in_i]
                out[out_i + 1] = raw[in_i + 1]
                out[out_i + 2] = raw[in_i + 2]
            else:
                inv = 255 - a
                out[out_i] = (raw[in_i] * a + 255 * inv + 127) // 255
                out[out_i + 1] = (raw[in_i + 1] * a + 255 * inv + 127) // 255
                out[out_i + 2] = (raw[in_i + 2] * a + 255 * inv + 127) // 255
            in_i += 4
            out_i += 3
        return RGBImage(width=w, height=h, data=bytes(out))
    rgb = im.convert("RGB")
    w, h = rgb.size
    return RGBImage(width=w, height=h, data=rgb.tobytes())


def _from_ndarray(arr: Any) -> RGBImage:
    shape = tuple(arr.shape)
    if len(shape) == 2:
        h, w = shape
        channels = 1
    elif len(shape) == 3 and shape[2] in (1, 3, 4):
        h, w, channels = shape
    else:
        raise ValueError(f"Unsupported array shape for image: {shape}")

    dtype_kind = getattr(arr.dtype, "kind", "u")
    if dtype_kind == "f":
        max_val = float(arr.max()) if arr.size else 0.0
        scale = 255.0 if max_val <= 1.0 + 1e-6 else 1.0
        arr_u8 = (arr * scale).clip(0, 255).astype("uint8")
    else:
        arr_u8 = arr.astype("uint8")

    raw = arr_u8.tobytes()
    if channels == 3:
        return RGBImage(width=int(w), height=int(h), data=raw)
    n_px = int(w) * int(h)
    out = bytearray(n_px * 3)
    if channels == 1:
        out_i = 0
        for p in range(n_px):
            v = raw[p]
            out[out_i] = v
            out[out_i + 1] = v
            out[out_i + 2] = v
            out_i += 3
    else:
        in_i = 0
        out_i = 0
        for _ in range(n_px):
            a = raw[in_i + 3]
            inv = 255 - a
            out[out_i] = (raw[in_i] * a + 255 * inv + 127) // 255
            out[out_i + 1] = (raw[in_i + 1] * a + 255 * inv + 127) // 255
            out[out_i + 2] = (raw[in_i + 2] * a + 255 * inv + 127) // 255
            in_i += 4
            out_i += 3
    return RGBImage(width=int(w), height=int(h), data=bytes(out))


def load_image(source: ImageLike) -> RGBImage:
    """Coerce a file path, PNG bytes, RGBImage, PIL Image, or NumPy array into RGBImage."""
    if isinstance(source, RGBImage):
        return source
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as fh:
            raw = fh.read()
        loaded = _try_load_with_pil(raw)
        return loaded if loaded is not None else decode_png(raw)
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
        loaded = _try_load_with_pil(raw_bytes)
        return loaded if loaded is not None else decode_png(raw_bytes)
    if hasattr(source, "convert") and hasattr(source, "tobytes") and hasattr(source, "size"):
        return _from_pil_image(source)
    if hasattr(source, "shape") and hasattr(source, "dtype") and hasattr(source, "tobytes"):
        return _from_ndarray(source)
    raise TypeError(f"Unsupported image input type: {type(source).__name__}")


def resize_box(img: RGBImage, max_side: int) -> RGBImage:
    """Box-filter downsample an image so max(width, height) <= max_side."""
    if max_side <= 0:
        raise ValueError(f"max_side must be positive, got {max_side}")
    w, h = img.width, img.height
    if max(w, h) <= max_side:
        return img

    if w >= h:
        nw = max_side
        nh = max(1, round(h * max_side / w))
    else:
        nh = max_side
        nw = max(1, round(w * max_side / h))

    raw = img.data
    out = bytearray(nw * nh * 3)
    row_stride = w * 3

    # Exact integer factor fast path (e.g., 1024x1024 -> 256x256 is 4x4)
    if w % nw == 0 and h % nh == 0:
        fx = w // nw
        fy = h // nh
        area = fx * fy
        half = area >> 1
        out_i = 0
        for oy in range(nh):
            sy0 = oy * fy
            for ox in range(nw):
                sx0 = ox * fx
                sr = sg = sb = 0
                for dy in range(fy):
                    base = (sy0 + dy) * row_stride + sx0 * 3
                    for _ in range(fx):
                        sr += raw[base]
                        sg += raw[base + 1]
                        sb += raw[base + 2]
                        base += 3
                out[out_i] = (sr + half) // area
                out[out_i + 1] = (sg + half) // area
                out[out_i + 2] = (sb + half) // area
                out_i += 3
        return RGBImage(width=nw, height=nh, data=bytes(out))

    # General box-averaging path
    out_i = 0
    for oy in range(nh):
        y0 = (oy * h) // nh
        y1 = max(y0 + 1, ((oy + 1) * h) // nh)
        for ox in range(nw):
            x0 = (ox * w) // nw
            x1 = max(x0 + 1, ((ox + 1) * w) // nw)
            sr = sg = sb = 0
            count = (y1 - y0) * (x1 - x0)
            for sy in range(y0, y1):
                base = sy * row_stride + x0 * 3
                for _ in range(x1 - x0):
                    sr += raw[base]
                    sg += raw[base + 1]
                    sb += raw[base + 2]
                    base += 3
            half = count >> 1
            out[out_i] = (sr + half) // count
            out[out_i + 1] = (sg + half) // count
            out[out_i + 2] = (sb + half) // count
            out_i += 3
    return RGBImage(width=nw, height=nh, data=bytes(out))
