"""Network architectures: Stage 1 `GatekeeperCNN` and Stage 2 `MixViT` (two Mix-ViT variants, see below).

See `set_mixvit_variant`: "normalized" (full training, single-split evaluation, k-fold) vs "legacy" (experiments, 5-fold CV runs and their ensemble evaluation)."""
import os
import math
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from os.path import join as pjoin
from scipy import stats
from config import PRETRAINED_NPZ


MIXVIT_VARIANT = {"name": "normalized"}
_MASK_CFG = {"no_cls_swap": False}      # only used by the "legacy" variant

def set_mixvit_variant(name):
    assert name in ("normalized", "legacy"), name
    MIXVIT_VARIANT["name"] = name

def set_no_cls_swap(flag):
    _MASK_CFG["no_cls_swap"] = bool(flag)

# ============================================================================
# Stage 1: Pretrained Binary Gatekeeper CNN
# ============================================================================
class GatekeeperCNN(nn.Module):
    """Stage 1 gate. Input: (B, 1, 224, 224) in [0, 1]. Output: one logit per window."""
    IMAGENET_GRAY_MEAN, IMAGENET_GRAY_STD = 0.449, 0.226

    def __init__(self, dropout_rate=0.3, backbone="resnet18d", pretrained=True, pooling="catavgmax"):
        super().__init__()
        self.backbone_name, self.pooling = backbone, pooling
        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=1, num_classes=0)
        nf = self.backbone.num_features
        in_f = nf * 2 if pooling in ("catavgmax", "region") else nf
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_f), nn.Dropout(dropout_rate),
            nn.Linear(in_f, 128), nn.GELU(), nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        )

    def _pool(self, fmap):
        if self.pooling == "avg":
            return fmap.mean(dim=(2, 3))
        if self.pooling == "region":
            r = F.adaptive_avg_pool2d(fmap, (5, 1)).flatten(2)
            return torch.cat([r.mean(2), r.amax(2)], dim=1)
        return torch.cat([fmap.mean(dim=(2, 3)), fmap.amax(dim=(2, 3))], dim=1)

    def forward(self, x):
        x = (x - self.IMAGENET_GRAY_MEAN) / self.IMAGENET_GRAY_STD
        fmap = self.backbone.forward_features(x)
        return self.classifier(self._pool(fmap)).squeeze(-1)

    def param_groups(self):
        return list(self.backbone.named_parameters()), list(self.classifier.named_parameters())

def build_gatekeeper(cfg, pretrained=None):
    return GatekeeperCNN(dropout_rate=cfg["dropout"], backbone=cfg["backbone"],
                         pretrained=cfg["pretrained"] if pretrained is None else pretrained,
                         pooling=cfg["pooling"])

# ============================================================================
# Stage 2: Mix-ViT (ResNetV2-50 + Part Grouping + ViT)
# ============================================================================
def np2th(weights, conv=False):
    if conv: weights = weights.transpose([3, 2, 0, 1])
    return torch.from_numpy(weights)

class StdConv2d(nn.Conv2d):
    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)

def conv3x3(cin, cout, stride=1, groups=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=bias, groups=groups)

def conv1x1(cin, cout, stride=1, bias=False):
    return StdConv2d(cin, cout, kernel_size=1, stride=stride, padding=0, bias=bias)

class PreActBottleneck(nn.Module):
    def __init__(self, cin, cout=None, cmid=None, stride=1):
        super().__init__()
        cout = cout or cin
        cmid = cmid or cout // 4
        self.gn1 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv1 = conv1x1(cin, cmid, bias=False)
        self.gn2 = nn.GroupNorm(32, cmid, eps=1e-6)
        self.conv2 = conv3x3(cmid, cmid, stride, bias=False)
        self.gn3 = nn.GroupNorm(32, cout, eps=1e-6)
        self.conv3 = conv1x1(cmid, cout, bias=False)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or cin != cout:
            self.downsample = conv1x1(cin, cout, stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):
        residual = x
        if hasattr(self, 'downsample'): residual = self.gn_proj(self.downsample(x))
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        return self.relu(residual + y)

    def load_from(self, weights, n_block, n_unit):
        with torch.no_grad():
            self.conv1.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "conv1/kernel")], conv=True))
            self.conv2.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "conv2/kernel")], conv=True))
            self.conv3.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "conv3/kernel")], conv=True))
            self.gn1.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "gn1/scale")]).view(-1))
            self.gn1.bias.copy_(np2th(weights[pjoin(n_block, n_unit, "gn1/bias")]).view(-1))
            self.gn2.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "gn2/scale")]).view(-1))
            self.gn2.bias.copy_(np2th(weights[pjoin(n_block, n_unit, "gn2/bias")]).view(-1))
            self.gn3.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "gn3/scale")]).view(-1))
            self.gn3.bias.copy_(np2th(weights[pjoin(n_block, n_unit, "gn3/bias")]).view(-1))
            if hasattr(self, 'downsample'):
                self.downsample.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "conv_proj/kernel")], conv=True))
                self.gn_proj.weight.copy_(np2th(weights[pjoin(n_block, n_unit, "gn_proj/scale")]).view(-1))
                self.gn_proj.bias.copy_(np2th(weights[pjoin(n_block, n_unit, "gn_proj/bias")]).view(-1))

class ResNetV2(nn.Module):
    def __init__(self, block_units=(3, 4, 9), width_factor=1):
        super().__init__()
        width = int(64 * width_factor)
        self.num_features = width * 16
        self.root = nn.Sequential(OrderedDict([
            ('conv', StdConv2d(3, width, kernel_size=7, stride=2, bias=False, padding=3)),
            ('gn', nn.GroupNorm(32, width, eps=1e-6)),
            ('relu', nn.ReLU(inplace=True)),
            ('pool', nn.MaxPool2d(kernel_size=3, stride=2, padding=0)),
        ]))
        self.body = nn.Sequential(OrderedDict([
            ('block1', nn.Sequential(OrderedDict([('unit1', PreActBottleneck(cin=width, cout=width * 4, cmid=width))] +
                     [(f'unit{i}', PreActBottleneck(cin=width * 4, cout=width * 4, cmid=width)) for i in range(2, block_units[0] + 1)]))),
            ('block2', nn.Sequential(OrderedDict([('unit1', PreActBottleneck(cin=width * 4, cout=width * 8, cmid=width * 2, stride=2))] +
                     [(f'unit{i}', PreActBottleneck(cin=width * 8, cout=width * 8, cmid=width * 2)) for i in range(2, block_units[1] + 1)]))),
            ('block3', nn.Sequential(OrderedDict([('unit1', PreActBottleneck(cin=width * 8, cout=width * 16, cmid=width * 4, stride=2))] +
                     [(f'unit{i}', PreActBottleneck(cin=width * 16, cout=width * 16, cmid=width * 4)) for i in range(2, block_units[2] + 1)]))),
        ]))

    def forward(self, x): return self.body(self.root(x))

    def load_from(self, weights):
        with torch.no_grad():
            self.root.conv.weight.copy_(np2th(weights["conv_root/kernel"], conv=True))
            self.root.gn.weight.copy_(np2th(weights["gn_root/scale"]).view(-1))
            self.root.gn.bias.copy_(np2th(weights["gn_root/bias"]).view(-1))
        for bname, block in self.body.named_children():
            for uname, unit in block.named_children(): unit.load_from(weights, n_block=bname, n_unit=uname)

class GroupingUnit(nn.Module):
    def __init__(self, in_channels, num_parts):
        super().__init__()
        self.num_parts = num_parts
        self.in_channels = in_channels
        self.weight = nn.Parameter(torch.FloatTensor(num_parts, in_channels, 1, 1))
        self.smooth_factor = nn.Parameter(torch.FloatTensor(num_parts))
        nn.init.kaiming_normal_(self.weight)
        self.weight.data.clamp_(min=1e-5)
        nn.init.constant_(self.smooth_factor, 0)

    def forward(self, inputs):
        if MIXVIT_VARIANT["name"] == "legacy":
            batch_size, in_channels, input_h, input_w = inputs.size()
            grouping_centers = self.weight.contiguous().view(1, self.num_parts, self.in_channels).expand(batch_size, -1, -1)
            inputs_cx = inputs.contiguous().view(batch_size, self.in_channels, input_h * input_w)
            cx = torch.bmm(grouping_centers, inputs_cx).contiguous().view(batch_size, self.num_parts, input_h, input_w)
            x_sq = inputs.pow(2).sum(1, keepdim=True).expand(-1, self.num_parts, -1, -1)
            c_sq = grouping_centers.pow(2).sum(2).unsqueeze(2).unsqueeze(3).expand(-1, -1, input_h, input_w)
            beta = torch.sigmoid(self.smooth_factor).unsqueeze(0).unsqueeze(2).unsqueeze(3).expand(batch_size, -1, input_h, input_w)
            assign = F.softmax((2 * cx - x_sq - c_sq).clamp(max=0.0) / beta, dim=1)
            x = inputs.contiguous().view(batch_size, self.in_channels, -1).permute(0, 2, 1)
            assign_flat = assign.contiguous().view(batch_size, self.num_parts, -1)
            qx = torch.bmm(assign_flat, x)
            sum_ass = torch.sum(assign_flat, dim=2, keepdim=True).expand(-1, -1, self.in_channels).clamp(min=1e-5)
            sigma = (torch.sigmoid(self.smooth_factor) / 2).sqrt()
            out = ((qx / sum_ass) - grouping_centers) / sigma.unsqueeze(0).unsqueeze(2)
            return F.normalize(out, dim=2).permute(0, 2, 1), assign
        else:
            batch_size, in_channels, input_h, input_w = inputs.size()
            inputs_norm = F.normalize(inputs, dim=1)
            centers_norm = F.normalize(self.weight.contiguous().view(1, self.num_parts, self.in_channels), dim=2).expand(batch_size, -1, -1)
            inputs_cx = inputs_norm.contiguous().view(batch_size, self.in_channels, input_h * input_w)
            cx = torch.bmm(centers_norm, inputs_cx).contiguous().view(batch_size, self.num_parts, input_h, input_w)
            beta = (torch.sigmoid(self.smooth_factor) * 0.5 + 0.05).view(1, self.num_parts, 1, 1)
            assign = F.softmax((2 * cx - 2.0) / beta, dim=1)
            x = inputs_norm.contiguous().view(batch_size, self.in_channels, -1).permute(0, 2, 1)
            assign_flat = assign.contiguous().view(batch_size, self.num_parts, -1)
            qx = torch.bmm(assign_flat, x)
            sum_ass = torch.sum(assign_flat, dim=2, keepdim=True).clamp(min=1e-5)
            out = (qx / sum_ass) - centers_norm
            return F.normalize(out, dim=2).permute(0, 2, 1), assign

def shaping_loss(assign, radius=2, std=0.4, num_parts=5, alpha=1.0, beta=0.001, eps=1e-5):
    device = assign.device
    batch_size = assign.shape[0]
    size = 2 * radius + 1
    weight = torch.ones(size, size, device=device)
    for i in range(-radius, radius + 1):
        for j in range(-radius, radius + 1):
            weight[i + radius][j + radius] = math.exp(-(i*i + j*j) / (2 * std * std))
    weight = (weight / weight.sum()).view(1, 1, size, size).expand(num_parts, 1, size, size)
    assign_smooth = F.conv2d(assign, weight, groups=num_parts)
    part_occ = F.adaptive_max_pool2d(assign_smooth, (1, 1)).squeeze(-1).squeeze(-1)
    emp_dist, _ = part_occ.sort(dim=0, descending=False)
    grid_points = (torch.arange(1., 2 * batch_size, 2., device=device) / (2 * batch_size)).cpu().numpy()
    prior_dist = torch.tensor(stats.beta.ppf(grid_points, a=alpha, b=beta), device=device).float().unsqueeze(1)
    return ((emp_dist + eps).log() - (prior_dist + eps).log()).abs().mean()

class PartEmbeddings(nn.Module):
    def __init__(self, hidden_size, in_channels, num_parts, dropout_rate):
        super().__init__()
        self.patch_embeddings = nn.Conv2d(in_channels=in_channels, out_channels=hidden_size, kernel_size=1, stride=1)
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_parts + 1, hidden_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = self.patch_embeddings(x.unsqueeze(-1)).flatten(2).transpose(-1, -2)
        x = torch.cat((cls_tokens, x), dim=1)
        return self.dropout(x + self.position_embeddings)

class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, attn_dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.all_head_size = self.num_heads * self.head_size
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj_dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=-1)
        self.softmax_cls = nn.Softmax(dim=-2)

    def _split_heads(self, x):
        new_shape = x.size()[:-1] + (self.num_heads, self.head_size)
        return x.view(*new_shape).permute(0, 2, 1, 3)

    def forward(self, x):
        q = self._split_heads(self.query(x))
        k = self._split_heads(self.key(x))
        v = self._split_heads(self.value(x))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_size)
        probs = self.attn_dropout(self.softmax(scores))
        context = torch.matmul(probs, v).permute(0, 2, 1, 3).contiguous()
        context = context.view(*context.size()[:-2], self.all_head_size)
        out = self.proj_dropout(self.out(context))
        contribution = self.softmax_cls(scores)[:, :, :, 0]
        return out, probs, contribution

class Mlp(nn.Module):
    def __init__(self, hidden_size, mlp_dim, dropout_rate):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden_size)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x): return self.dropout(self.fc2(self.dropout(self.act(self.fc1(x)))))

class Block(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout_rate, attn_dropout):
        super().__init__()
        self.hidden_size = hidden_size
        self.attention_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.ffn_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads, attn_dropout)
        self.ffn = Mlp(hidden_size, mlp_dim, dropout_rate)

    def forward(self, x):
        x_att, weights, contribution = self.attn(self.attention_norm(x))
        x = x + x_att
        x = x + self.ffn(self.ffn_norm(x))
        return x, weights, contribution

    def load_from(self, weights, n_block):
        root, h = f"Transformer/encoderblock_{n_block}", self.hidden_size
        att = "MultiHeadDotProductAttention_1"
        with torch.no_grad():
            for name, lin in (("query", self.attn.query), ("key", self.attn.key), ("value", self.attn.value), ("out", self.attn.out)):
                lin.weight.copy_(np2th(weights[pjoin(root, att, name, "kernel")]).contiguous().view(h, h).t())
                lin.bias.copy_(np2th(weights[pjoin(root, att, name, "bias")]).contiguous().view(-1))
            self.ffn.fc1.weight.copy_(np2th(weights[pjoin(root, "MlpBlock_3/Dense_0", "kernel")]).t())
            self.ffn.fc1.bias.copy_(np2th(weights[pjoin(root, "MlpBlock_3/Dense_0", "bias")]).contiguous().view(-1))
            self.ffn.fc2.weight.copy_(np2th(weights[pjoin(root, "MlpBlock_3/Dense_1", "kernel")]).t())
            self.ffn.fc2.bias.copy_(np2th(weights[pjoin(root, "MlpBlock_3/Dense_1", "bias")]).contiguous().view(-1))
            self.attention_norm.weight.copy_(np2th(weights[pjoin(root, "LayerNorm_0", "scale")]).contiguous().view(-1))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(root, "LayerNorm_0", "bias")]).contiguous().view(-1))
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(root, "LayerNorm_2", "scale")]).contiguous().view(-1))
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(root, "LayerNorm_2", "bias")]).contiguous().view(-1))

def generate_masks(weights, contribution, topk=0.2):
    if MIXVIT_VARIANT["name"] == "legacy":
        n_patches = weights.shape[-1]
        scores = weights[:, :, 0, :].mean(1)
        if _MASK_CFG["no_cls_swap"]:
            scores = scores.clone()
            scores[:, 0] = float("-inf")      # never swap the CLS token
        k = max(1, int(round(topk * n_patches)))
        _, max_inx = torch.topk(scores, k, dim=1)
        return max_inx
    part_scores = weights[:, :, 0, 1:].mean(1)  # indices 1..5 only (never overwrite CLS token 0!)
    k = max(1, int(round(topk * part_scores.shape[-1])))
    _, max_inx = torch.topk(part_scores, k, dim=1)
    return max_inx + 1

class MixTokenModule(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout_rate, attn_dropout, mask_topk):
        super().__init__()
        self.mask_encoder_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mask_block = Block(hidden_size, num_heads, mlp_dim, dropout_rate, attn_dropout)
        self.mask_topk = mask_topk

    def forward(self, x, weights, contributions):
        mask_idxs = generate_masks(weights, contributions, self.mask_topk)
        x = x.clone()
        B = x.size(0)
        for j in range(B):
            k = torch.randint(0, B, (1,)).item()
            while k == j and B > 1: k = torch.randint(0, B, (1,)).item()
            x[j, mask_idxs[j, :], :] = x[k, mask_idxs[k, :], :]
        mask_hidden_states, _, _ = self.mask_block(x)
        return self.mask_encoder_norm(mask_hidden_states), mask_idxs

class PartTokenEncoder(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_dim, num_layers, dropout_rate, attn_dropout, use_mask, mask_topk):
        super().__init__()
        self.use_mask = use_mask
        self.layers = nn.ModuleList([Block(hidden_size, num_heads, mlp_dim, dropout_rate, attn_dropout) for _ in range(num_layers)])
        self.encoder_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        if use_mask: self.mask_module = MixTokenModule(hidden_size, num_heads, mlp_dim, dropout_rate, attn_dropout, mask_topk)

    def forward(self, hidden_states, run_mask=True):
        run_mask = self.use_mask and run_mask
        pre_states, weights, contribution = None, None, None
        for i, layer in enumerate(self.layers):
            if run_mask and i == len(self.layers) - 1: pre_states = hidden_states.clone()
            hidden_states, weights, contribution = layer(hidden_states)
        encoded = self.encoder_norm(hidden_states)
        if run_mask:
            mask_encoded, mask_idxs = self.mask_module(pre_states, weights, contribution)
            return encoded, mask_encoded, mask_idxs
        return encoded, None, None

class PartTokenViT(nn.Module):
    def __init__(self, num_classes, in_channels=1024, num_parts=5, hidden_size=768, num_heads=12,
                 mlp_dim=3072, num_layers=2, dropout_rate=0.3, attn_dropout=0.0, use_mask=True, mask_topk=0.2):
        super().__init__()
        self.num_classes = num_classes
        self.num_parts = num_parts
        self.use_mask = use_mask
        self.embeddings = PartEmbeddings(hidden_size, in_channels, num_parts, dropout_rate)
        self.encoder = PartTokenEncoder(hidden_size, num_heads, mlp_dim, num_layers, dropout_rate, attn_dropout, use_mask, mask_topk)
        self.head = nn.Linear(hidden_size, num_classes)
        if use_mask:
            self.mask_head = nn.Linear(hidden_size, num_parts + 1)
            self.mask_cls_head = nn.Linear(hidden_size, num_classes)

    def forward(self, x, labels=None, class_weights=None, label_smoothing=0.0):
        tokens = self.embeddings(x)
        encoded, mask_encoded, mask_idxs = self.encoder(tokens, run_mask=labels is not None)
        logits = self.head(encoded[:, 0])
        if labels is None: return logits, None
        ce_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        ce_loss = ce_criterion(logits.float(), labels.view(-1))
        mask_ce_loss, bce_loss = None, None
        if self.use_mask:
            n_tokens = self.num_parts + 1
            mask_labels = torch.zeros(x.size(0), n_tokens, device=x.device)
            mask_labels.scatter_(1, mask_idxs, 1.0)
            mask_logits = self.mask_head(mask_encoded[:, 0])
            bce_loss = nn.BCEWithLogitsLoss()(mask_logits.float(), mask_labels)
            mask_cls_logits = self.mask_cls_head(mask_encoded[:, 0])
            mask_ce_loss = ce_criterion(mask_cls_logits.float(), labels.view(-1))
        return ce_loss, mask_ce_loss, bce_loss, logits

    def load_from(self, weights, load_blocks=True):
        loaded = ["embeddings.cls_token", "embeddings.patch_embeddings", "encoder.encoder_norm"]
        with torch.no_grad():
            self.embeddings.cls_token.copy_(np2th(weights["cls"]))
            self.encoder.encoder_norm.weight.copy_(np2th(weights["Transformer/encoder_norm/scale"]).contiguous().view(-1))
            self.encoder.encoder_norm.bias.copy_(np2th(weights["Transformer/encoder_norm/bias"]).contiguous().view(-1))
            self.embeddings.patch_embeddings.weight.copy_(np2th(weights["embedding/kernel"], conv=True))
            self.embeddings.patch_embeddings.bias.copy_(np2th(weights["embedding/bias"]).contiguous().view(-1))
        if load_blocks:
            try:
                for i, layer in enumerate(self.encoder.layers):
                    layer.load_from(weights, i)
                    loaded.append(f"encoder.layers.{i}.")
                if self.use_mask:
                    self.encoder.mask_module.mask_block.load_from(weights, len(self.encoder.layers) - 1)
                    with torch.no_grad():
                        self.encoder.mask_module.mask_encoder_norm.weight.copy_(self.encoder.encoder_norm.weight)
                        self.encoder.mask_module.mask_encoder_norm.bias.copy_(self.encoder.encoder_norm.bias)
                    loaded += ["encoder.mask_module.mask_block.", "encoder.mask_module.mask_encoder_norm"]
            except KeyError as e:
                print(f"WARNING: could not load ViT encoder blocks ({e}); they stay randomly initialised.")
        return loaded

class MixViTNet(nn.Module):
    def __init__(self, num_classes, num_parts=5, hidden_size=768, num_heads=12,
                 mlp_dim=3072, num_layers=2, dropout_rate=0.3, attn_dropout=0.0,
                 resnet_block_units=(3, 4, 9), resnet_width_factor=1, use_mask=True, mask_topk=0.2):
        super().__init__()
        self.backbone = ResNetV2(block_units=resnet_block_units, width_factor=resnet_width_factor)
        self.grouping = GroupingUnit(self.backbone.num_features, num_parts)
        self.head = PartTokenViT(num_classes=num_classes, in_channels=self.backbone.num_features, num_parts=num_parts,
                                 hidden_size=hidden_size, num_heads=num_heads, mlp_dim=mlp_dim, num_layers=num_layers,
                                 dropout_rate=dropout_rate, attn_dropout=attn_dropout, use_mask=use_mask, mask_topk=mask_topk)
        self.num_parts = num_parts

    def forward(self, x, labels=None, class_weights=None, label_smoothing=0.0):
        x = x * 2.0 - 1.0
        feat_map = self.backbone(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            global_feat, assign = self.grouping(feat_map.float())
        if labels is not None:
            ce_loss, mask_ce_loss, bce_loss, logits = self.head(global_feat, labels, class_weights=class_weights,
                                                                label_smoothing=label_smoothing)
            return ce_loss, mask_ce_loss, bce_loss, logits, assign
        logits, _ = self.head(global_feat)
        return logits, assign

    def load_pretrained_backbone(self, npz_path, load_blocks=True):
        weights = np.load(npz_path)
        self.backbone.load_from(weights)
        loaded = ["backbone."] + ["head." + p for p in self.head.load_from(weights, load_blocks=load_blocks)]
        return loaded

    def compute_loss(self, ce_loss, mask_ce_loss, bce_loss, assign, shape_loss_weight=0.1, mask_cls_weight=1.0, mask_weight=1.0):
        loss = ce_loss
        parts = {'ce': ce_loss.detach()}
        if shape_loss_weight > 0:
            with torch.autocast(device_type=assign.device.type, enabled=False):
                s_loss = shaping_loss(assign.float(), radius=2, std=0.4, num_parts=self.num_parts, alpha=1.0, beta=0.001)
            loss = loss + shape_loss_weight * s_loss
            parts['shape'] = s_loss.detach()
        if mask_ce_loss is not None:
            loss = loss + mask_cls_weight * mask_ce_loss
            parts['mask_ce'] = mask_ce_loss.detach()
        if bce_loss is not None:
            loss = loss + mask_weight * bce_loss
            parts['mask_bce'] = bce_loss.detach()
        return loss, parts

class MixViT(nn.Module):
    def __init__(self, num_classes, dropout_rate=0.3, pretrained_path=None, mask_topk=0.2, load_vit_blocks=True):
        super().__init__()
        self.model = MixViTNet(
            num_classes=num_classes, num_parts=5, hidden_size=768, num_heads=12,
            mlp_dim=3072, num_layers=2, dropout_rate=dropout_rate, attn_dropout=0.0,
            resnet_block_units=(3, 4, 9), resnet_width_factor=1, use_mask=True, mask_topk=mask_topk
        )
        self.class_weights = None
        self.label_smoothing = 0.0
        self.pretrained_prefixes = []
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"Loading pretrained Mix-ViT weights from '{pretrained_path}' (ViT blocks: {load_vit_blocks})...")
            self.pretrained_prefixes = ["model." + p for p in self.model.load_pretrained_backbone(pretrained_path, load_blocks=load_vit_blocks)]
        elif pretrained_path:
            print(f"WARNING: {pretrained_path} not found; Stage 2 starts from random weights.")

    def set_class_weights(self, weights_tensor):
        self.class_weights = weights_tensor

    def forward(self, x, labels=None):
        return self.model(x, labels=labels, class_weights=self.class_weights, label_smoothing=self.label_smoothing)

    def compute_loss(self, ce_loss, mask_ce_loss, bce_loss, assign, **kwargs):
        return self.model.compute_loss(ce_loss, mask_ce_loss, bce_loss, assign, **kwargs)

    def param_groups(self):
        pre, new = [], []
        for n, p in self.named_parameters():
            (pre if any(n.startswith(px) for px in self.pretrained_prefixes) else new).append((n, p))
        return pre, new

def build_mixvit(num_classes, cfg, pretrained=True):
    return MixViT(num_classes=num_classes, dropout_rate=cfg["dropout"], mask_topk=cfg["mask_topk"],
                  pretrained_path=PRETRAINED_NPZ if pretrained else None, load_vit_blocks=cfg["load_vit_blocks"])
