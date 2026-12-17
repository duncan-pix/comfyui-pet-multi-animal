"""Multi-animal photos: one clean cutout per animal.

Pet Split Animals (+ masks): the same split as Pet Split Animals, plus, for every crop, the SAM 3
outline of this animal ("own") and of every other animal ("others"), cropped to match. It also drops
animals whose head is not visible (Qwen3-VL "head_visible": false), so a pair of legs at the edge of
the photo does not become a portrait of its own.
Pet Remove Other Animals: removes the other animals from a background-removal mask, so a crop of
two cuddling cats keeps only the cat it was made for. The other outlines are grown a few pixels
first (so no edge line of the other animal is left behind) but never into this animal's own
outline; thin strands and small islands that are left over are dropped.

Tested locally on 7 multi-pet and 4 single-pet photos (Dec 2026): one face per cutout on every
multi-pet photo, single-pet cutouts unchanged."""
import json
import os
import re
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .pet_names import DEFAULT_FONT, _font_choices, draw_names, format_names

_BOX = re.compile(r'"bbox_2d"\s*:\s*\[([^\]]*)\]')
_HEAD = re.compile(r'"head_visible"\s*:\s*(true|false)', re.I)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _parse(boxes, w, h):
    """[(x0, y0, x1, y1, head_visible or None)] in pixels. head_visible is read from the same
    JSON object as the box; when the model writes no objects, plain boxes are used."""
    out = []
    objects = re.findall(r"\{[^{}]*\}", boxes) or [boxes]
    for obj in objects:
        for m in _BOX.finditer(obj):
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m.group(1))[:4]]
            if len(nums) == 4 and nums[2] > nums[0] and nums[3] > nums[1]:
                hv = _HEAD.search(obj)
                out.append((nums[0] * w / 1000, nums[1] * h / 1000, nums[2] * w / 1000, nums[3] * h / 1000,
                            None if not hv else hv.group(1).lower() == "true"))
    return out


def _mask_box(m):
    ys, xs = torch.nonzero(m, as_tuple=True)
    if len(xs) == 0:
        return None
    return (xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1)


def _instances(mask_batches, h, w, threshold=0.5):
    """All SAM instance masks as bool [H, W], resized to the photo, duplicates (the same animal found
    by two text prompts) removed."""
    found = []
    for mb in mask_batches:
        if mb is None:
            continue
        if mb.dim() == 2:
            mb = mb[None]
        for m in mb:
            if m.shape != (h, w):
                m = F.interpolate(m[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
            m = m > threshold
            if m.sum() < 16:
                continue
            area = m.sum().item()
            if any((m & f).sum().item() / min(area, f.sum().item()) > 0.8 for f in found):
                continue
            found.append(m)
    return found


def _split_merged(boxes, inst, inside=0.7, min_share=0.3, claim=0.3, min_box=0.2):
    """The double check: Qwen3-VL sometimes draws one box around two animals that lie together
    (two grey tabbies -> one "cats" box). When one box holds two or more separate, large SAM outlines
    that no other box claims, the box is replaced by one box per outline. An outline counts for a
    box when at least `inside` of it lies in the box; it is claimed by another box when its own box
    overlaps that box by IoU >= `claim`; outlines smaller than `min_share` of the biggest one in the
    box (a toy, a reflection, a piece) are ignored, and so is every outline whose own box is smaller
    than `min_box` of the biggest Qwen box: a split is only for two big animals lying together."""
    ibox = [_mask_box(m) for m in inst]
    area = [m.sum().item() for m in inst]
    biggest = max(((b[2] - b[0]) * (b[3] - b[1]) for b in boxes), default=0)
    out = []
    for b in boxes:
        x0, y0, x1, y1 = (int(v) for v in b[:4])
        inner = []
        for n, m in enumerate(inst):
            if m[max(0, y0):y1 + 1, max(0, x0):x1 + 1].sum().item() < inside * area[n]:
                continue
            if any(k is not b and _iou(ibox[n], k) >= claim and _iou(ibox[n], k) > _iou(ibox[n], b) for k in boxes):
                continue
            inner.append(n)
        if len(inner) >= 2:
            big = max(area[n] for n in inner)
            parts = [n for n in inner if area[n] >= min_share * big
                     and (ibox[n][2] - ibox[n][0]) * (ibox[n][3] - ibox[n][1]) >= min_box * biggest]
            if len(parts) >= 2:
                print("[PetSplitAnimalsMasks] one box held %d animals (SAM): split" % len(parts))
                out += [(*ibox[n], b[4]) for n in parts]
                continue
        out.append(b)
    return out


class PetSplitAnimalsMasks:
    """Pet Split Animals, plus the SAM 3 masks of this animal and of the other animals for every crop.
    Connect one or more SAM3_Detect outputs (individual_masks on, run on the whole photo with text
    prompts such as "cat", "dog", "animal") to sam_masks."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "boxes": ("STRING", {"forceInput": True,
                                 "tooltip": 'Qwen3-VL text with "bbox_2d": [x1, y1, x2, y2] (0-1000) and optionally "head_visible".'}),
            "pad": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.5, "step": 0.01,
                              "tooltip": "Margin added around each box, as a share of the box size."}),
            "min_size": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "Skip animals smaller than this share of the largest one."}),
            "max_animals": ("INT", {"default": 6, "min": 1, "max": 20}),
            "drop_headless": ("BOOLEAN", {"default": True,
                                          "tooltip": 'Skip animals marked "head_visible": false (legs or a back at the edge of the photo).'}),
        }, "optional": {
            "sam_masks": ("MASK",),
            "sam_masks_2": ("MASK",),
            "sam_masks_3": ("MASK",),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("animals", "own", "others")
    OUTPUT_IS_LIST = (True, True, True)
    FUNCTION = "split"
    CATEGORY = "pet_portrait"

    def split(self, image, boxes, pad, min_size, max_animals, drop_headless,
              sam_masks=None, sam_masks_2=None, sam_masks_3=None):
        img = image[:1]
        h, w = img.shape[1:3]
        found = sorted(_parse(boxes, w, h), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        dedup = []
        for b in found:
            if all(_iou(b, k) < 0.6 for k in dedup):  # the model sometimes lists one animal twice
                dedup.append(b)
        inst = _instances([sam_masks, sam_masks_2, sam_masks_3], h, w)
        if inst:  # double check with SAM: one box around two animals becomes two boxes
            found, dedup = sorted(_split_merged(dedup, inst), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True), []
            for b in found:
                if all(_iou(b, k) < 0.6 for k in dedup):
                    dedup.append(b)
        kept = list(dedup)
        if kept:
            largest = (kept[0][2] - kept[0][0]) * (kept[0][3] - kept[0][1])
            kept = [b for b in kept if (b[2] - b[0]) * (b[3] - b[1]) >= min_size * largest]
        if drop_headless:
            kept = [b for b in kept if b[4] is not False]
        kept = kept[:max_animals]

        # match every detected animal (kept or not) to one SAM instance, best overlap first
        ibox = [_mask_box(m) for m in inst]
        pairs = sorted(((_iou(b, ib), i, n) for i, b in enumerate(dedup) for n, ib in enumerate(ibox)),
                       reverse=True)
        match, used = {}, set()
        for score, i, n in pairs:
            if score >= 0.3 and i not in match and n not in used:
                match[i] = n
                used.add(n)
        empty = torch.zeros((h, w), dtype=torch.bool)

        def masks_for(b):
            i = dedup.index(b)
            own = inst[match[i]] if i in match else empty
            others = empty.clone()
            for j, n in match.items():
                if j != i:
                    others |= inst[n]
            return own, others

        if len(kept) < 2:  # one animal (or none): the photo passes through unchanged
            if len(kept) == 1:
                own, others = masks_for(kept[0])
            else:
                own, others = empty, empty
            return ([img], [own.float()[None]], [others.float()[None]])

        kept.sort(key=lambda b: b[0])  # left to right, so file numbers follow the photo
        crops, owns, otherss = [], [], []
        for b in kept:
            x0, y0, x1, y1 = b[:4]
            px, py = (x1 - x0) * pad, (y1 - y0) * pad
            cx0, cy0 = max(0, int(x0 - px)), max(0, int(y0 - py))
            cx1, cy1 = min(w, int(x1 + px + 0.5)), min(h, int(y1 + py + 0.5))
            own, others = masks_for(b)
            crops.append(img[:, cy0:cy1, cx0:cx1].clone())
            owns.append(own[cy0:cy1, cx0:cx1].float()[None].clone())
            otherss.append(others[cy0:cy1, cx0:cx1].float()[None].clone())
        return (crops, owns, otherss)


def _dilate(m, r):
    return F.max_pool2d(m[None], 2 * r + 1, stride=1, padding=r)[0] if r > 0 else m


def _erode(m, r):
    return -F.max_pool2d(-m[None], 2 * r + 1, stride=1, padding=r)[0] if r > 0 else m


def _keep_big_pieces(b, share):
    """b: bool [H, W] at low resolution. Keep connected pieces of at least `share` of the biggest."""
    h, w = b.shape
    flat = b.flatten().tolist()
    lab = [0] * (h * w)
    sizes = [0]
    for start in range(h * w):
        if flat[start] and not lab[start]:
            n = len(sizes)
            sizes.append(0)
            lab[start] = n
            q = deque([start])
            while q:
                p = q.popleft()
                sizes[n] += 1
                y, x = divmod(p, w)
                for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= yy < h and 0 <= xx < w:
                        pp = yy * w + xx
                        if flat[pp] and not lab[pp]:
                            lab[pp] = n
                            q.append(pp)
    if len(sizes) == 1:
        return b
    big = max(sizes)
    good = {n for n, s in enumerate(sizes) if n and s >= share * big}
    return torch.tensor([l in good for l in lab], dtype=torch.bool).reshape(h, w)


class PetRemoveOtherAnimals:
    """Remove the other animals from this animal's background-removal mask. With no other animals
    (a single-pet photo) the mask passes through unchanged."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK", {"tooltip": "Background-removal mask of this crop (it may hold several animals)."}),
            "own": ("MASK", {"tooltip": "SAM outline of this animal, from Pet Split Animals (+ masks)."}),
            "others": ("MASK", {"tooltip": "SAM outlines of the other animals, from Pet Split Animals (+ masks)."}),
            "grow": ("INT", {"default": 5, "min": 0, "max": 64,
                             "tooltip": "Grow the other animals' outlines by this many pixels, so their edge goes too."}),
            "strand": ("INT", {"default": 2, "min": 0, "max": 16,
                               "tooltip": "Remove leftover strands up to about twice this many pixels thick."}),
            "min_piece": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 1.0, "step": 0.01,
                                    "tooltip": "Drop leftover pieces smaller than this share of the biggest piece."}),
        }}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "apply"
    CATEGORY = "pet_portrait"

    def apply(self, mask, own, others, grow, strand, min_piece):
        m = mask[:1].float()
        h, w = m.shape[1:]

        def fit(x):
            x = x[:1].float()
            if x.shape[1:] != (h, w):
                x = F.interpolate(x[None], size=(h, w), mode="nearest")[0]
            return x > 0.5

        oth, mine = fit(others), fit(own)
        if not oth.any():
            return (mask,)
        cut = _dilate(oth.float(), grow) > 0.5
        cut &= ~mine  # never into this animal's own outline
        out = m * (~cut).float()

        # drop thin strands and small islands left by the other animals
        b = (out > 0.5).float()
        b = _dilate(_erode(b, strand), strand) > 0.5
        small = F.interpolate(b.float()[None], size=(max(1, h // 4), max(1, w // 4)), mode="nearest")[0, 0] > 0.5
        keep = _keep_big_pieces(small, min_piece)
        keep = F.interpolate(keep.float()[None, None], size=(h, w), mode="nearest")[0] > 0.5
        keep &= b
        keep = _dilate(keep.float(), 3) > 0.5  # give the soft fur edge back
        return (out * keep.float(),)


class PetGroupAspect:
    """Gives every group portrait (two or more animals) exactly the same shape, 5:4 by default; a
    single-animal portrait passes through unchanged. Put it just before the final Save Image. A group
    that is too wide loses a few columns of plain background at the sides (or, if an animal reaches
    the sides, gets more background on top); one that is too narrow gets more background on both
    sides. The background colour is taken from the top corners, so it matches the flat backdrop."""

    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "animals": ("IMAGE", {"tooltip": "The animals output of Pet Split Animals: its count tells a group from a single portrait."}),
            "aspect": ("FLOAT", {"default": 1.25, "min": 0.5, "max": 3.0, "step": 0.01,
                                 "tooltip": "Group shape as width / height: 1.25 = 5:4 landscape."}),
        }, "optional": {
            "single_shift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.2, "step": 0.01,
                                       "tooltip": "Single-animal portraits only: move the animal down by this share of "
                                                  "the height (plain background added on top, the bust runs further "
                                                  "past the bottom edge). Same size, no rescaling."}),
            "head_box": ("STRING", {"forceInput": True,
                                    "tooltip": 'Optional Qwen3-VL "bbox_2d" (0-1000) on this image of the lowest part '
                                               "of the face, e.g. the nose-and-mouth box. The shift is reduced so it "
                                               "stays at least min_below above the bottom edge (long faces such as horses)."}),
            "min_below": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 0.5, "step": 0.01,
                                    "tooltip": "With head_box: free height kept below that box, as a share of the height."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "fix"
    CATEGORY = "pet_portrait"

    def fix(self, image, animals, aspect, single_shift=None, head_box=None, min_below=None):
        aspect = aspect[0]
        shift = single_shift[0] if single_shift else 0.0
        if len(animals) < 2:
            if shift > 0 and head_box:
                shift = safe_shift(shift, head_box[0], min_below[0] if min_below else 0.12)
            return ([shift_down(img, shift) for img in image] if shift > 0 else list(image),)
        return ([group_aspect(img, aspect) for img in image],)


def safe_shift(shift, head_text, min_below=0.12):
    """Largest shift <= shift that keeps the bottom of the face box (Qwen "bbox_2d", 0-1000, e.g. nose
    and mouth) at least min_below of the height above the bottom edge. No usable box: the shift is
    kept as is. A cat or dog (mouth at about 0.6-0.72) keeps 0.15; a horse (mouth at 0.86) gets ~0.02."""
    m = re.search(r'"bbox_2d"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', head_text or "")
    if not m:
        return shift
    bottom = float(m.group(4)) / 1000
    if not 0.2 < bottom <= 1.0:
        return shift
    room = max(0.0, 1.0 - min_below - bottom)
    if room < shift:
        print("[PetGroupAspect] long face: single shift %.2f -> %.2f" % (shift, room))
    return min(shift, room)


def shift_down(img, share):
    """Move the picture down by share of its height: background rows on top, bottom rows dropped."""
    h, c = img.shape[1], img.shape[3]
    dy = int(round(h * share))
    if dy <= 0:
        return img
    corners = torch.cat([img[:, :16, :16].reshape(-1, c), img[:, :16, -16:].reshape(-1, c)])
    bg = corners.median(0).values.to(img)
    return torch.cat([bg.expand(img.shape[0], dy, img.shape[2], c), img[:, :h - dy]], 1)


def group_aspect(img, aspect, tol=0.06):
    """img: BxHxWxC. Returns it at the same height with width exactly round(height * aspect)
    (2100 x 1680 for a 1680-high portrait at 5:4)."""
    h, w = img.shape[1:3]
    c = img.shape[3]
    corners = torch.cat([img[:, :16, :16].reshape(-1, c), img[:, :16, -16:].reshape(-1, c)])
    bg = corners.median(0).values.to(img)
    tw = int(round(h * aspect))
    if tw == w:
        return img
    if tw < w:
        x0 = (w - tw) // 2
        cut = torch.cat([img[:, :, :x0], img[:, :, x0 + tw:]], 2)
        if (cut - bg).abs().amax(-1).max() <= tol:  # only plain background at the sides: trim it
            return img[:, :, x0:x0 + tw].clone()
        # an animal reaches the sides: add background on top to get the shape, then scale to the height
        th = int(round(w / aspect))
        big = torch.cat([bg.expand(img.shape[0], th - h, w, c), img], 1)
        return F.interpolate(big.movedim(-1, 1), size=(h, tw), mode="bicubic", antialias=True,
                             align_corners=False).movedim(1, -1).clamp(0, 1)
    left = (tw - w) // 2
    out = bg.expand(img.shape[0], h, tw, c).clone()
    out[:, :, left:left + w] = img
    return out


class PetRevertAccessories:
    """After the "restore lost details" paste (PetFeatureUncrop): where Qwen3-VL finds something the
    animal wears (glasses, hat, bow...), put the painting from before the paste back, so the paste
    cannot copy accessories from the photo into the portrait. The SDXL strength mask is cleared there
    too, so the painting pass treats that area like the rest of the fur."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Portrait after the paste (PetFeatureUncrop image)."}),
            "original": ("IMAGE", {"tooltip": "The same portrait before the paste."}),
            "mask": ("MASK", {"tooltip": "PetFeatureUncrop mask (where the paste changed the portrait)."}),
            "boxes": ("STRING", {"forceInput": True,
                                 "tooltip": 'Qwen3-VL "bbox_2d" (0-1000) of the accessories on the portrait; [] = none.'}),
            "grow": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                               "tooltip": "Each box is enlarged by this share of its size."}),
            "feather": ("INT", {"default": 8, "min": 0, "max": 64, "tooltip": "Soft edge in pixels."}),
            "max_box": ("FLOAT", {"default": 0.35, "min": 0.01, "max": 1.0, "step": 0.01,
                                  "tooltip": "Safety: boxes larger than this share of the image are ignored "
                                             "(a box around a whole animal would undo every restored detail)."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "revert"
    CATEGORY = "pet_portrait/multi_animal"

    def revert(self, image, original, mask, boxes, grow, feather, max_box):
        h, w = image.shape[1], image.shape[2]
        m = revert_mask(boxes, w, h, grow, feather, max_box).to(image)
        if original.shape[1:3] != image.shape[1:3] or float(m.max()) == 0:
            return (image, mask)
        out = image * (1 - m[None, :, :, None]) + original.to(image) * m[None, :, :, None]
        mk = mask if mask.shape[-2:] == m.shape else F.interpolate(mask[:, None].float(), size=(h, w), mode="bilinear")[:, 0]
        return (out, (mk * (1 - m)).to(mask))


def revert_mask(boxes, w, h, grow, feather, max_box):
    m = torch.zeros(h, w)
    for x0, y0, x1, y1, _ in _parse(boxes or "", w, h):
        if (x1 - x0) * (y1 - y0) > max_box * w * h:
            continue
        gx, gy = (x1 - x0) * grow / 2, (y1 - y0) * grow / 2
        a, b = int(max(0, x0 - gx)), int(max(0, y0 - gy))
        c, d = int(min(w, x1 + gx + 1)), int(min(h, y1 + gy + 1))
        m[b:d, a:c] = 1
    if feather > 0 and float(m.max()) > 0:
        k = 2 * feather + 1
        m = F.avg_pool2d(m[None, None], k, 1, feather)[0, 0]
        m = F.avg_pool2d(m[None, None], k, 1, feather)[0, 0]
    return m.clamp(0, 1)



class PetNameText:
    """Writes the pet names in the empty space above the animals: one name, or "Name & Name" for two.
    Always in the same place; a long name is drawn smaller instead of moving. Fill the names in by hand
    to test, or override name_1 / name_2 through the API (e.g. from an order form)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The finished portrait."}),
            "name_1": ("STRING", {"default": "", "tooltip": "First pet's name. Leave both empty for no text."}),
            "name_2": ("STRING", {"default": "", "tooltip": "Second pet's name (optional): written as 'name_1 & name_2'."}),
            "font": (_font_choices(), {"tooltip": "Put .ttf/.otf files in this package's fonts/ folder to add fonts."}),
            "colour": ("STRING", {"default": "auto",
                                  "tooltip": "'auto' = a dark shade of the background colour, or a hex colour like #3A3A3A."}),
            "center_y": ("FLOAT", {"default": 0.13, "min": 0.0, "max": 1.0, "step": 0.005,
                                   "tooltip": "Height of the text centre on group portraits (2+ pets), as a share of the image height. "
                                              "Pets start at 0.20 or lower, so keep it below about 0.14."}),
            "max_size": ("FLOAT", {"default": 0.085, "min": 0.01, "max": 0.3, "step": 0.005,
                                   "tooltip": "Largest font size, as a share of the image height (short names)."}),
            "max_width": ("FLOAT", {"default": 0.8, "min": 0.1, "max": 1.0, "step": 0.01,
                                    "tooltip": "The text never gets wider than this share of the image width."}),
        }, "optional": {
            "solo_center_y": ("FLOAT", {"default": 0.13, "min": 0.0, "max": 1.0, "step": 0.005,
                                        "tooltip": "Height of the text centre on single-pet portraits. "
                                                   "Pets start at 0.20 or lower, so keep it below about 0.14."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "text")
    FUNCTION = "write"
    CATEGORY = "pet_portrait/multi_animal"

    def write(self, image, name_1, name_2, font, colour, center_y, max_size, max_width, solo_center_y=None):
        from PIL import Image
        text = format_names(name_1, name_2)
        if not text:
            return (image, "")
        out = []
        for frame in image:
            pil = Image.fromarray((frame.cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8))
            pil = draw_names(pil, text, font, colour, center_y, max_size, max_width, solo_center_y=solo_center_y)
            out.append(torch.from_numpy(np.asarray(pil).astype(np.float32) / 255.0))
        return (torch.stack(out).to(image.device), text)


NODE_CLASS_MAPPINGS = {"PetSplitAnimalsMasks": PetSplitAnimalsMasks, "PetRemoveOtherAnimals": PetRemoveOtherAnimals,
                       "PetGroupAspect": PetGroupAspect, "PetRevertAccessories": PetRevertAccessories,
                       "PetNameText": PetNameText}
NODE_DISPLAY_NAME_MAPPINGS = {"PetSplitAnimalsMasks": "Pet Split Animals (+ masks)",
                              "PetRemoveOtherAnimals": "Pet Remove Other Animals",
                              "PetGroupAspect": "Pet Group Aspect (5:4 groups)",
                              "PetRevertAccessories": "Pet Revert Accessories (no pasted glasses/hats)",
                              "PetNameText": "Pet Name Text (names above the pets)"}
