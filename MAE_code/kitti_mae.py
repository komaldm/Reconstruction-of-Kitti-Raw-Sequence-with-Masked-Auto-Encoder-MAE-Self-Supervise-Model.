
from __future__ import annotations

import re
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block, PatchEmbed

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ENCODERS = {
    "base": dict(embed_dim=768, depth=12, num_heads=12),
    "large": dict(embed_dim=1024, depth=24, num_heads=16),
}

# Meta's released checkpoints. "visualize" = full MAE (encoder + decoder) trained with a
# plain pixel loss, released for reconstruction demos; the ganloss variant adds a GAN loss
# for sharper images. "pretrain" = encoder only (norm-pix loss), used for fine-tuning.
META_URLS = {
    ("base", "mae"): "https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_base.pth",
    ("large", "mae"): "https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_large.pth",
    ("large", "mae_gan"): "https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_large_ganloss.pth",
}
HF_REPOS = {"base": "facebook/vit-mae-base", "large": "facebook/vit-mae-large"}
TIMM_ENCODERS = {"base": "vit_base_patch16_224.mae", "large": "vit_large_patch16_224.mae"}
# Fixed 2-D sin-cos position embedding (identical formula to the reference code)
def _sincos_1d(dim: int, pos: np.ndarray) -> np.ndarray:
    omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = np.einsum("m,d->md", pos.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def sincos_2d(dim: int, grid_h: int, grid_w: int, cls_token: bool = True) -> torch.Tensor:
    """(1, [1+] grid_h*grid_w, dim). Row-major token order; first half encodes the column
    index and second half the row index, as in the reference implementation."""
    xs, ys = np.meshgrid(np.arange(grid_w, dtype=np.float64), np.arange(grid_h, dtype=np.float64))
    emb = np.concatenate([_sincos_1d(dim // 2, xs), _sincos_1d(dim // 2, ys)], axis=1)
    if cls_token:
        emb = np.concatenate([np.zeros([1, dim]), emb], axis=0)
    return torch.from_numpy(emb).float().unsqueeze(0)

# Model
class MAE(nn.Module):
    def __init__(self, size: str = "base", img_size=(192, 640), patch_size: int = 16,
                 decoder_dim: int = 512, decoder_depth: int = 8, decoder_heads: int = 16,
                 mask_ratio: float = 0.75, norm_pix_loss: bool = False, drop_path: float = 0.0):
        super().__init__()
        if size not in ENCODERS:
            raise ValueError(f"size must be one of {list(ENCODERS)}")
        img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        if any(s % patch_size for s in img_size):
            raise ValueError(f"image size {img_size} must be divisible by {patch_size}")
        if not 0 < mask_ratio < 1:
            raise ValueError("mask_ratio must be in (0, 1)")
        cfg = ENCODERS[size]
        dim, norm = cfg["embed_dim"], partial(nn.LayerNorm, eps=1e-6)
        self.size, self.img_size, self.patch_size = size, img_size, patch_size
        self.grid = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.embed_dim, self.mask_ratio, self.norm_pix_loss = dim, mask_ratio, norm_pix_loss
        self.decoder_cfg = dict(decoder_dim=decoder_dim, decoder_depth=decoder_depth,
                                decoder_heads=decoder_heads)

        # encoder
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos_embed", sincos_2d(dim, *self.grid), persistent=False)
        # stochastic depth (regulariser), linearly increasing over encoder blocks; off by default
        rates = np.linspace(0, drop_path, cfg["depth"]).tolist()
        self.blocks = nn.ModuleList([Block(dim, cfg["num_heads"], 4.0, qkv_bias=True, norm_layer=norm,
                                           drop_path=rates[i]) for i in range(cfg["depth"])])
        self.norm = norm(dim)

        # decoder
        self.decoder_embed = nn.Linear(dim, decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.register_buffer("decoder_pos_embed", sincos_2d(decoder_dim, *self.grid), persistent=False)
        self.decoder_blocks = nn.ModuleList([Block(decoder_dim, decoder_heads, 4.0, qkv_bias=True, norm_layer=norm)
                                             for _ in range(decoder_depth)])
        self.decoder_norm = norm(decoder_dim)
        self.decoder_pred = nn.Linear(decoder_dim, patch_size ** 2 * 3, bias=True)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self._init_weights()

    # -- initialisation identical to the reference ---------------------------
    def _init_weights(self):
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # -- helpers ---------------------------------------------------------------
    def normalize(self, rgb01: torch.Tensor) -> torch.Tensor:
        return (rgb01 - self.mean) / self.std

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) -> (B, N, p*p*3), each patch flattened as (p, p, 3)."""
        p, (gh, gw) = self.patch_size, self.grid
        x = imgs.reshape(imgs.shape[0], 3, gh, p, gw, p)
        return torch.einsum("nchpwq->nhwpqc", x).reshape(imgs.shape[0], gh * gw, p * p * 3)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        p, (gh, gw) = self.patch_size, self.grid
        x = x.reshape(x.shape[0], gh, gw, p, p, 3)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(x.shape[0], 3, gh * p, gw * p)

    def to_rgb(self, patches_normalized: torch.Tensor) -> torch.Tensor:
        """Normalised-space patches -> RGB [0,1] patches (only valid without norm_pix_loss)."""
        b, n, _ = patches_normalized.shape
        x = patches_normalized.reshape(b, n, -1, 3)
        x = x * self.std.view(1, 1, 1, 3) + self.mean.view(1, 1, 1, 3)
        return x.reshape(b, n, -1)

    # -- masking ---------------------------------------------------------------
    @staticmethod
    def random_masking(x: torch.Tensor, mask_ratio: float, generator=None):
        b, n, d = x.shape
        keep = int(n * (1 - mask_ratio))
        noise = torch.rand(b, n, device=x.device, generator=generator)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :keep]
        x_kept = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, d))
        mask = torch.ones(b, n, device=x.device)
        mask[:, :keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        return x_kept, mask, ids_restore

    # -- forward ---------------------------------------------------------------
    def forward_encoder(self, x, mask_ratio, generator=None):
        x = self.patch_embed(x) + self.pos_embed[:, 1:]
        x, mask, ids_restore = self.random_masking(x, mask_ratio, generator)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        n_mask = ids_restore.shape[1] + 1 - x.shape[1]
        mask_tokens = self.mask_token.to(x.dtype).expand(x.shape[0], n_mask, -1)
        x_ = torch.cat([x[:, 1:], mask_tokens], dim=1)
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[2]))
        x = torch.cat([x[:, :1], x_], dim=1) + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        return self.decoder_pred(self.decoder_norm(x))[:, 1:]

    def forward(self, imgs_normalized, mask_ratio=None, generator=None):
        """Returns (pred, mask): pred (B,N,p*p*3) in normalised space, mask (B,N) with 1 = hidden."""
        latent, mask, ids_restore = self.forward_encoder(
            imgs_normalized, self.mask_ratio if mask_ratio is None else mask_ratio, generator)
        return self.forward_decoder(latent, ids_restore), mask

    def loss(self, imgs_normalized, pred, mask):
        """Mean squared error on hidden patches only (reference forward_loss), computed in fp32."""
        target = self.patchify(imgs_normalized).float()
        if self.norm_pix_loss:
            mean, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
            target = (target - mean) / (var + 1e-6) ** 0.5
        per_patch = (pred.float() - target).square().mean(-1)
        return (per_patch * mask).sum() / mask.sum()

    @torch.no_grad()
    def encode(self, imgs_normalized):
        """Unmasked encoder for downstream use. Returns patch tokens (B, N, D), row-major
        over self.grid; the CLS token is dropped."""
        x = self.patch_embed(imgs_normalized) + self.pos_embed[:, 1:]
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 1:]

    # -- export for the VO model -------------------------------------------------
    def encoder_state_dict(self):
        return {k: v for k, v in self.state_dict().items()
                if k.startswith(("patch_embed.", "blocks.", "norm.")) or k == "cls_token"}

    def config(self):
        return dict(size=self.size, img_size=list(self.img_size), patch_size=self.patch_size,
                    mask_ratio=self.mask_ratio, norm_pix_loss=self.norm_pix_loss, **self.decoder_cfg)

    @classmethod
    def load_encoder_for_vo(cls, path, device="cpu"):
        """Rebuild the encoder from mae_encoder_best.pth. Use model.encode(model.normalize(rgb01))."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        model = cls(size=cfg["size"], img_size=cfg["img_size"], decoder_depth=1)
        missing = set(model.encoder_state_dict()) - set(ckpt["encoder"])
        if missing:
            raise ValueError(f"encoder checkpoint is missing {sorted(missing)[:5]}")
        model.load_state_dict(ckpt["encoder"], strict=False)
        del model.decoder_blocks, model.decoder_pred, model.decoder_embed, model.decoder_norm
        return model.to(device).eval()
# Loading pretrained weights (Meta .pth, Hugging Face, timm, or our own files)
_FIXED = ("pos_embed", "decoder_pos_embed")   # sin-cos, recomputed for our grid


def _unwrap(state):
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    return {k.removeprefix("module.").removeprefix("_orig_mod."): v
            for k, v in state.items() if torch.is_tensor(v)}


def _from_hf(state):
    """Hugging Face ViTMAEForPreTraining keys -> reference keys (q, k, v fused into qkv).
    Handles the hub file names (vit.encoder.layer.N.attention.attention.query, ...) and the
    newer in-memory names (vit.layers.N.attention.q_proj, ...)."""
    out, qkv = {}, {}
    layer = {"layernorm_before": "norm1", "layernorm_after": "norm2",
             "attention.output.dense": "attn.proj", "attention.o_proj": "attn.proj",
             "intermediate.dense": "mlp.fc1", "output.dense": "mlp.fc2",
             "mlp.fc1": "mlp.fc1", "mlp.fc2": "mlp.fc2"}
    qkv_names = {"query": "q", "key": "k", "value": "v", "q_proj": "q", "k_proj": "k", "v_proj": "v"}
    for k, v in state.items():
        m = re.match(r"(vit\.encoder\.layer|vit\.layers|decoder\.decoder_layers)\.(\d+)\.(.+)\.(weight|bias)$", k)
        if m:
            base = ("blocks" if m.group(1).startswith("vit") else "decoder_blocks") + f".{m.group(2)}"
            name, kind = m.group(3), m.group(4)
            qkv_part = re.match(r"attention\.(?:attention\.)?(query|key|value|q_proj|k_proj|v_proj)$", name)
            if qkv_part:
                qkv.setdefault((base, kind), {})[qkv_names[qkv_part.group(1)]] = v
            elif name in layer:
                out[f"{base}.{layer[name]}.{kind}"] = v
            continue
        simple = {"vit.embeddings.cls_token": "cls_token",
                  "vit.embeddings.patch_embeddings.projection.weight": "patch_embed.proj.weight",
                  "vit.embeddings.patch_embeddings.projection.bias": "patch_embed.proj.bias",
                  "vit.layernorm.weight": "norm.weight", "vit.layernorm.bias": "norm.bias",
                  "decoder.mask_token": "mask_token"}
        if k in simple:
            out[simple[k]] = v
        elif k.startswith("decoder.") and k.split(".")[1] in ("decoder_embed", "decoder_norm", "decoder_pred"):
            out[k.removeprefix("decoder.")] = v
    for (base, kind), parts in qkv.items():
        out[f"{base}.attn.qkv.{kind}"] = torch.cat([parts["q"], parts["k"], parts["v"]], 0)
    return out


def load_pretrained(model: MAE, state, source: str = "", require_decoder: bool = True):
    """Copy matching tensors into the model and report what was loaded."""
    state = _unwrap(state)
    if any(k.startswith("vit.") for k in state):
        state = _from_hf(state)
    own = model.state_dict()
    loaded, wrong_shape = {}, []
    for k, v in state.items():
        if k in _FIXED or k not in own:
            continue
        if v.shape != own[k].shape:
            wrong_shape.append(f"{k}: {tuple(v.shape)} vs {tuple(own[k].shape)}")
        else:
            loaded[k] = v
    enc_keys = [k for k in own if k.startswith(("patch_embed.", "blocks.", "norm.")) or k == "cls_token"]
    dec_keys = [k for k in own if k not in enc_keys]
    missing_enc = [k for k in enc_keys if k not in loaded]
    missing_dec = [k for k in dec_keys if k not in loaded]
    if missing_enc or wrong_shape:
        raise ValueError(f"Pretrained weights do not fit MAE-{model.size}: missing encoder tensors "
                         f"{missing_enc[:6]}, shape mismatches {wrong_shape[:6]}")
    if require_decoder and missing_dec:
        raise ValueError(f"{source} has no usable decoder (missing {missing_dec[:6]}). "
                         "Use --init timm_encoder to train a new decoder instead.")
    model.load_state_dict(loaded, strict=False)
    print(f"[init] {source}: encoder {len(enc_keys)}/{len(enc_keys)} tensors, "
          f"decoder {len(dec_keys) - len(missing_dec)}/{len(dec_keys)} tensors")
    if "pos_embed" in state:   # sanity check of our sin-cos against the file's
        n = state["pos_embed"].shape[1] - 1
        g = int(round(n ** 0.5))
        if g * g == n and state["pos_embed"].shape[2] == model.embed_dim:
            diff = (sincos_2d(model.embed_dim, g, g) - state["pos_embed"].float().cpu()).abs().max().item()
            print(f"[init] position-embedding check vs checkpoint: max |diff| = {diff:.2e}")
            if diff > 1e-3:
                print("[init] WARNING: position embeddings differ; this file may use learned positions")
    return model


def init_model(model: MAE, init: str, init_path: str | None = None):
    """init: 'mae' / 'mae_gan' (full Meta MAE), 'timm_encoder' (encoder only), 'scratch'.
    init_path: a local checkpoint file (Meta .pth, HF .safetensors/.bin, or our own)."""
    if init == "scratch":
        print("[init] random weights")
        return model
    need_decoder = init != "timm_encoder"
    if init_path:
        path = Path(init_path)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)
        return load_pretrained(model, state, str(path), require_decoder=need_decoder)
    if init == "timm_encoder":
        import timm
        name = TIMM_ENCODERS[model.size]
        state = timm.create_model(name, pretrained=True, num_classes=0).state_dict()
        return load_pretrained(model, state, f"timm {name}", require_decoder=False)
    url = META_URLS.get((model.size, init))
    if url is None:
        raise ValueError(f"--init {init} is not available for --model {model.size}")
    try:
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=False)
        return load_pretrained(model, state, url)
    except Exception as error:  # fall back to the Hugging Face copy of the same model
        if init != "mae":
            raise
        print(f"[init] Meta download failed ({error}); trying Hugging Face {HF_REPOS[model.size]}")
        from huggingface_hub import hf_hub_download
        try:
            from safetensors.torch import load_file
            state = load_file(hf_hub_download(HF_REPOS[model.size], "model.safetensors"))
        except Exception:
            state = torch.load(hf_hub_download(HF_REPOS[model.size], "pytorch_model.bin"),
                               map_location="cpu", weights_only=False)
        return load_pretrained(model, state, f"huggingface {HF_REPOS[model.size]}")