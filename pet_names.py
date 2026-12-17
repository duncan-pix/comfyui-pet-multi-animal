"""Pet names above the portrait: shared by the ComfyUI node (PetNameText) and the Testing Studio preview.
Needs only Pillow, so the studio can use it without PyTorch or numpy."""

import os

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
DEFAULT_FONT = "default (Aileron, built into Pillow)"
HOUSE_FONT = "Montserrat-Light.ttf"  # SIL Open Font License, see fonts/OFL.txt


def _font_choices():
    try:
        own = sorted(f for f in os.listdir(FONT_DIR) if f.lower().endswith((".ttf", ".otf")))
    except OSError:
        own = []
    own.sort(key=lambda f: f != HOUSE_FONT)  # the house font first: ComfyUI picks the first entry by default
    return own + [DEFAULT_FONT]


def _load_font(name, size):
    from PIL import ImageFont
    path = os.path.join(FONT_DIR, name or "")
    if name and name != DEFAULT_FONT and os.path.isfile(path):
        return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)  # Aileron, a free sans font bundled with Pillow >= 10.1
    except TypeError:  # older Pillow
        return ImageFont.truetype("DejaVuSans.ttf", size)


def _capitalise(name):
    """First letter of every word upper-case, the rest kept as typed: 'luna' -> 'Luna',
    'mr. whiskers' -> 'Mr. Whiskers', 'McDuff' and 'DJ' stay as they are."""
    return " ".join("-".join(p[:1].upper() + p[1:] for p in word.split("-")) for word in name.split(" "))


def format_names(*names):
    """'Bella' | 'Bella & Max' | 'Bella, Max & Coco'. Empty names are skipped, spaces tidied."""
    clean = [_capitalise(" ".join(str(n).split())[:40]) for n in names if n and str(n).strip()]
    if len(clean) <= 1:
        return "".join(clean)
    return ", ".join(clean[:-1]) + " & " + clean[-1]


def _parse_colour(colour, bg):
    c = (colour or "auto").strip().lower()
    if c == "auto":  # a deep shade of the background colour
        return tuple(int(v * 0.18) for v in bg)
    c = c.lstrip("#")
    if len(c) == 6:
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    raise ValueError(f"Colour must be 'auto' or a hex colour like #3A3A3A, got {colour!r}")


def draw_names(img, text, font_name=HOUSE_FONT, colour="auto", center_y=0.13, max_size=0.085,
               max_width=0.8, min_size=0.03, solo_center_y=None):
    """Write `text` centred at a fixed height on every portrait: `center_y` (share of the image height) on
    group portraits (wider than tall), `solo_center_y` on single-pet portraits (taller than wide; None = same
    as center_y). The font starts at `max_size` and shrinks only as much as needed to fit `max_width`, so a long
    name gets smaller but never moves and never runs off the sides."""
    from PIL import ImageDraw
    if not text:
        return img
    img = img.convert("RGB")
    w, h = img.size
    corners = list(img.crop((0, 0, 8, 8)).getdata()) + list(img.crop((w - 8, 0, w, 8)).getdata())
    bg = [sorted(px[i] for px in corners)[len(corners) // 2] for i in range(3)]  # median background colour
    fill = _parse_colour(colour, bg)
    size = max(8, int(h * max_size))
    smallest = max(8, int(h * min_size))
    while True:
        font = _load_font(font_name, size)
        x0, _, x1, _ = font.getbbox(text)
        if x1 - x0 <= w * max_width or (size <= smallest and x1 - x0 <= w * 0.96) or size <= 8:
            break  # below min_size only when the text would otherwise run off the sides
        size = max(8, int(size * 0.94))
    y = solo_center_y if (h > w and solo_center_y is not None) else center_y
    ImageDraw.Draw(img).text((w / 2, h * y), text, font=font, fill=fill, anchor="mm")
    return img
