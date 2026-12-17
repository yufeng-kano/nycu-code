"""Differentiable EmbeddingGemma 2 image embedding for the text term.

Only importable in the EG2 environment (scripts/run_eg2.sh, transformers >= 5.18).

The reference path, SentenceTransformer.encode on a PIL image, does:

1. Processor (Gemma4ImageProcessor): resize the uint8 image with antialiased bicubic
   to the largest size that fits the soft-token budget and whose sides are multiples
   of 48 px (patch 16 x pooling kernel 3), rescale to [0, 1], cut it into 16 x 16
   patches (row-major, channel-last inside a patch), give every patch its (x, y)
   position and pad the list to budget x 9 patches with position (-1, -1).
2. Text sequence [bos, boi, image x n, eoi, eos], n = soft tokens of the image.
3. EmbeddingGemma2Model.forward: the vision tower turns the patches into n soft
   tokens, they replace the image placeholders, the bidirectional text Transformer
   runs over the whole sequence.
4. Mean over all n + 4 tokens of last_hidden_state, L2 normalization.

EmbeddingGemma2Image does steps 1 and 2 with torch ops on a float tensor, so the
gradient reaches the pixels, and calls the model's own forward for step 3. Two
differences from the processor: the resize runs on float pixels (the processor rounds
the resized uint8 image; the clamp to [0, 1] after the resize matches its clipping),
and the patch list is not padded (the vision tower masks padding patches out, and
the number of soft tokens comes from the patch count).

For a 224 px view each budget gives:

    budget   resized   patches   soft tokens
      70      384 px    24 x 24        64
     140      528 px    33 x 33       121
     280      768 px    48 x 48       256   (checkpoint default)
     560     1104 px    69 x 69       529
    1120     1584 px    99 x 99      1089

Default: budget 70 under bf16 autocast (outputs/smoke/eg2-gate/, 3090 Ti, 100 views
of 224 px per step, forward + backward, checkpointed chunks of 10 views):

    budget 70,  bf16: 3.7 s per step, peak 7.2 GB; cosine to encode() >= 0.996
    budget 140, bf16: 7.3 s per step, peak 11.5 GB (chunks of 5: 8.6 s, 7.0 GB)
    budget 280, bf16: 12.0 s per step, peak 21.7 GB (chunks of 5: 16.2 s, 12.1 GB)

float32 is about twice as slow at the same budget. Only budget 70 leaves room for
MoCo-v3 on the largest class (about 10.9 GB) on a 24 GB card at a usable speed. The
cost: on val the budget-70 linear probe is 58.0 against 68.6 at 280, and the text
AUROC is 5 to 9 points lower (outputs/analysis/eg2_probe/summary.md).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.models.gemma4.image_processing_gemma4 import (
    get_aspect_ratio_preserving_size,
)

from dermadrift.text_features import load_eg2


class EmbeddingGemma2Image(nn.Module):
    """Frozen EmbeddingGemma 2 image encoder: [N, 3, H, W] in [0, 1] -> [N, 768].

    Input convention: the same as the official feature extractors in
    src/drifting-distillation/src/extractors (raw RGB in [0, 1], no mean/std
    normalization; the distillation loop passes its augmented views as they are).
    The output is the L2-normalized pooled embedding in the shared image-text space,
    float32, differentiable with respect to x. All parameters are frozen.

    soft_tokens is the processor budget (70, 140, 280, 560 or 1120). autocast_dtype
    is the precision of the forward pass: None runs float32, torch.bfloat16 runs it
    under bf16 autocast. Either way it replaces the fp16 autocast of the distillation
    loop (fp16 was not tested with this model).
    """

    def __init__(
        self,
        soft_tokens: int = 70,
        autocast_dtype: torch.dtype | None = torch.bfloat16,
    ) -> None:
        super().__init__()
        st_model = load_eg2(device="cpu", soft_tokens=soft_tokens)
        processor = st_model[0].processor
        image_processor = processor.image_processor
        self.model = st_model[0].model.eval()
        for p in self.model.parameters():
            p.requires_grad_(requires_grad=False)
        self.soft_tokens = soft_tokens
        self.autocast_dtype = autocast_dtype
        self.patch_size: int = image_processor.patch_size
        self.pooling_kernel_size: int = image_processor.pooling_kernel_size
        tokenizer = processor.tokenizer
        self.bos_id: int = tokenizer.bos_token_id
        self.eos_id: int = tokenizer.eos_token_id
        self.boi_id: int = tokenizer.convert_tokens_to_ids(processor.boi_token)
        self.eoi_id: int = tokenizer.convert_tokens_to_ids(processor.eoi_token)
        self.image_id: int = processor.image_token_id

    def resized_size(self, height: int, width: int) -> tuple[int, int]:
        """Size the processor resizes an image of height x width to at this budget."""
        return get_aspect_ratio_preserving_size(
            height=height,
            width=width,
            patch_size=self.patch_size,
            max_patches=self.soft_tokens * self.pooling_kernel_size**2,
            pooling_kernel_size=self.pooling_kernel_size,
        )

    def forward(self, x: Tensor) -> Tensor:
        n, c, height, width = x.shape
        target_h, target_w = self.resized_size(height=height, width=width)
        p = self.patch_size
        ph, pw = target_h // p, target_w // p
        num_soft = ph * pw // self.pooling_kernel_size**2
        device = x.device
        with torch.autocast(
            device_type=device.type,
            dtype=self.autocast_dtype or torch.float32,
            enabled=self.autocast_dtype is not None,
        ):
            image = x.float()
            if (target_h, target_w) != (height, width):
                # Same kernel as torchvision resize on a tensor (PIL-style bicubic).
                image = F.interpolate(
                    input=image,
                    size=(target_h, target_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
            image = image.clamp(min=0.0, max=1.0)
            # [N, C, ph, p, pw, p] -> [N, ph, pw, p, p, C] -> [N, ph * pw, p * p * C]
            patches = (
                image.reshape(n, c, ph, p, pw, p)
                .permute(0, 2, 4, 3, 5, 1)
                .reshape(n, ph * pw, p * p * c)
            )
            # (x, y) of every patch, row-major, as the processor builds them.
            ys, xs = torch.meshgrid(
                torch.arange(ph, device=device),
                torch.arange(pw, device=device),
                indexing="ij",
            )
            positions = (
                torch.stack(tensors=(xs, ys), dim=-1)
                .reshape(1, ph * pw, 2)
                .expand(n, -1, -1)
            )
            input_ids = torch.tensor(
                data=[self.bos_id, self.boi_id]
                + [self.image_id] * num_soft
                + [self.eoi_id, self.eos_id],
                device=device,
            ).expand(n, -1)
            out = self.model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values=patches,
                image_position_ids=positions,
            )
            pooled = out.last_hidden_state.float().mean(dim=1)  # [N, 768]
        return F.normalize(input=pooled, dim=-1)
