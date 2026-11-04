"""Array-only DCAM visualization utilities; no torch dependency."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def plan_inputs(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Input and output must be separate, non-nested locations')
    paths = sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS) if source.is_dir() else [source]
    if not paths or any(p.suffix.lower() not in EXTENSIONS for p in paths):
        raise ValueError('No supported input images')
    seen, plan = set(), []
    for p in paths:
        relative = p.relative_to(source) if source.is_dir() else Path(p.name)
        stem = relative.with_suffix('')
        if stem.as_posix().casefold() in seen:
            raise ValueError(f'Same-stem output collision: {p}')
        seen.add(stem.as_posix().casefold())
        plan.append((p, relative, output/'images'/stem))
    return plan


def resize_response(response, size):
    response = np.asarray(response, dtype=np.float32)
    if response.ndim != 2 or not np.isfinite(response).all():
        raise ValueError('Response must be a finite 2D array')
    return np.array(Image.fromarray(response).resize(size, Image.Resampling.BILINEAR))


def normalize_pair(before, after):
    before, after = np.asarray(before), np.asarray(after)
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError('Paired maps must have identical 2D shapes')
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError('Nonfinite feature response')
    low = float(min(before.min(), after.min()))
    high = float(max(before.max(), after.max()))
    if high == low:
        return np.zeros_like(before), np.zeros_like(after), (low, high)
    return (before-low)/(high-low), (after-low)/(high-low), (low, high)


def heatmap_overlay(image, normalized, cmap='turbo', alpha=.45):
    from matplotlib import colormaps
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    if normalized.shape != rgb.shape[:2]:
        raise ValueError('Map and image size mismatch')
    colors = colormaps[cmap](np.clip(normalized, 0, 1))[..., :3]*255
    return Image.fromarray(np.round((1-alpha)*rgb+alpha*colors).astype(np.uint8))


def default_palette(classes):
    palette = [[0,0,0]] + [[(37*i)%256,(97*i+158)%256,(173*i+83)%256] for i in range(1,classes)]
    palette[1] = [0,180,70]
    return np.asarray(palette, dtype=np.uint8)


def load_gt(path, classes, size, encoding):
    with Image.open(path) as image:
        if image.size != size or image.mode not in ('P','L','I','I;16'):
            raise ValueError(f'GT must be a same-size indexed/grayscale mask: {path}')
        labels = np.array(image)
        palette = image.getpalette() if image.mode == 'P' else None
    if encoding == 'binary255':
        if classes != 2 or not set(np.unique(labels)).issubset({0,255}):
            raise ValueError('binary255 requires binary mask values 0/255')
        labels = (labels == 255).astype(np.uint8)
        palette = None
    elif labels.min() < 0 or labels.max() >= classes:
        raise ValueError('GT IDs outside model classes; choose correct mask encoding (no ignore-ID support)')
    if palette is not None:
        if len(palette) < classes*3:
            raise ValueError('GT palette too short')
        palette = np.array(palette[:classes*3], dtype=np.uint8).reshape(classes,3)
    else:
        palette = default_palette(classes)
    return labels.astype(np.uint8), palette


def indexed_mask(labels, palette):
    image = Image.fromarray(np.asarray(labels, dtype=np.uint8), mode='P')
    flat = np.asarray(palette, dtype=np.uint8).ravel().tolist()
    image.putpalette(flat+[0]*(768-len(flat)))
    return image


def panel(images, titles):
    if not images or len(images) != len(titles) or len({im.size for im in images}) != 1:
        raise ValueError('Panel needs equally sized images and one title each')
    width, height = images[0].size
    canvas = Image.new('RGB', (len(images)*width, height+36), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), 18)
    except OSError:
        font = ImageFont.load_default()
    for i,(image,title) in enumerate(zip(images,titles)):
        canvas.paste(image.convert('RGB'), (i*width,36))
        draw.text((i*width+12,8), title, fill='black', font=font)
    return canvas
