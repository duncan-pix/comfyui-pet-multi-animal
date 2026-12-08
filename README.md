# comfyui-pet-multi-animal

Two ComfyUI nodes that give one clean cutout per animal on photos with several pets.
They work alongside the existing Pet nodes (`comfyui-pet-portrait-v2`) and replace nothing.

| Node | What it does |
|---|---|
| **Pet Split Animals (+ masks)** (`PetSplitAnimalsMasks`) | Same split as `PetSplitAnimals` (one crop per animal from Qwen3-VL `bbox_2d` boxes), plus for every crop the SAM 3 outline of this animal (`own`) and of the other animals (`others`). Skips animals marked `"head_visible": false`. |
| **Pet Remove Other Animals** (`PetRemoveOtherAnimals`) | Removes the other animals from this crop's background-removal mask. Their outlines are grown a few pixels (never into this animal's own outline) and leftover strands and small islands are dropped. With no other animals the mask passes through unchanged. |

## Wiring

```
Load Image ─┬─ SAM3_Detect ("cat")    ─┐
            ├─ SAM3_Detect ("dog")    ─┼─ sam_masks / _2 / _3
            ├─ SAM3_Detect ("animal") ─┘        │
            └─ Qwen3-VL boxes ── Pet Split Animals (+ masks) ── animals ── RemoveBackground ── mask ─┐
                                              ├── own ─────────────────────────────────────────────── Pet Remove Other Animals ── mask
                                              └── others ──────────────────────────────────────────────┘
```

SAM3_Detect: `individual_masks` on, threshold 0.3, model `sam3.1_multiplex_fp16.safetensors`
(CheckpointLoaderSimple), text from CLIPTextEncode on the same checkpoint's CLIP.

Needs only PyTorch, which ComfyUI already has.
