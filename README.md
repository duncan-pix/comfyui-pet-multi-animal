# comfyui-pet-multi-animal

ComfyUI nodes for photos with several pets: one clean cutout per animal, and one fixed shape for group portraits.
They work alongside the existing Pet nodes (`comfyui-pet-portrait-v2`) and replace nothing.

| Node | What it does |
|---|---|
| **Pet Split Animals (+ masks)** (`PetSplitAnimalsMasks`) | Same split as `PetSplitAnimals` (one crop per animal from Qwen3-VL `bbox_2d` boxes), plus for every crop the SAM 3 outline of this animal (`own`) and of the other animals (`others`). Skips animals marked `"head_visible": false`. Double check with SAM: when Qwen draws one box around two big animals lying together, the box is split into one box per SAM outline (small outlines such as toys, reflections or pieces never cause a split). |
| **Pet Remove Other Animals** (`PetRemoveOtherAnimals`) | Removes the other animals from this crop's background-removal mask. Their outlines are grown a few pixels (never into this animal's own outline) and leftover strands and small islands are dropped. With no other animals the mask passes through unchanged. |
| **Pet Group Aspect (5:4 groups)** (`PetGroupAspect`) | Gives every group portrait (two or more animals) exactly the same shape, 5:4 by default (2100 x 1680 for a 1680-high portrait); a single-animal portrait passes through unchanged. Too wide: plain background is trimmed at the sides (if an animal reaches the sides, background is added on top and the picture is scaled to the height instead). Too narrow: background is added on both sides. Put it just before the final Save Image, with `animals` from Pet Split Animals. |
| **Pet Name Text (names above the pets)** (`PetNameText`) | Writes the pet names in the empty space above the animals: "Bella", or "Bella & Max" for two. Always centred at the same spot; a long name is drawn smaller instead of moving. Font: Aileron (free, built into Pillow) or any .ttf/.otf put in `fonts/`. Colour `auto` = a deep shade of the background. Both names empty = no text. Put it after Pet Group Aspect, just before the final Save Image. For an order form, override `name_1` / `name_2` through the RunComfy API. |

## Wiring

```
Load Image ─┬─ SAM3_Detect ("cat")    ─┐
            ├─ SAM3_Detect ("dog")    ─┼─ sam_masks / _2 / _3
            ├─ SAM3_Detect ("animal") ─┘        │
            └─ Qwen3-VL boxes ── Pet Split Animals (+ masks) ── animals ── RemoveBackground ── mask ─┐
                                              ├── own ─────────────────────────────────────────────── Pet Remove Other Animals ── mask
                                              └── others ──────────────────────────────────────────────┘
```

Group shape: `final image ── Pet Group Aspect (image; animals from Pet Split Animals) ── Save Image`.

SAM3_Detect: `individual_masks` on, threshold 0.3, model `sam3.1_multiplex_fp16.safetensors`
(CheckpointLoaderSimple), text from CLIPTextEncode on the same checkpoint's CLIP.

Needs only PyTorch, which ComfyUI already has.
