# coding:utf-8
import ast
import contextlib

import torch
import torch.nn as nn
from ultralytics.nn import tasks
from ultralytics.nn.modules.conv import CBAM, ChannelAttention, SpatialAttention

from .modules import BiFPNAdd2, BiFPNAdd3


def _custom_parse_model(d, ch, verbose=True):
    """Parse a YOLO model.yaml dictionary with local BiFPN and attention modules."""
    max_channels = float("inf")
    nc, act, scales = (d.get(x) for x in ("nc", "activation", "scales"))
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    if scales:
        scale = d.get("scale")
        if not scale:
            scale = tuple(scales.keys())[0]
            tasks.LOGGER.warning(f"WARNING ⚠️ no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    if act:
        tasks.Conv.default_act = eval(act)
        if verbose:
            tasks.LOGGER.info(f"{tasks.colorstr('activation:')} {act}")

    if verbose:
        tasks.LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")

    repeatable_modules = (
        tasks.Classify,
        tasks.Conv,
        tasks.ConvTranspose,
        tasks.GhostConv,
        tasks.Bottleneck,
        tasks.GhostBottleneck,
        tasks.SPP,
        tasks.SPPF,
        tasks.DWConv,
        tasks.Focus,
        tasks.BottleneckCSP,
        tasks.C1,
        tasks.C2,
        tasks.C2f,
        tasks.C3,
        tasks.C3TR,
        tasks.C3Ghost,
        nn.ConvTranspose2d,
        tasks.DWConvTranspose2d,
        tasks.C3x,
        tasks.RepC3,
    )
    repeat_blocks = (
        tasks.BottleneckCSP,
        tasks.C1,
        tasks.C2,
        tasks.C2f,
        tasks.C3,
        tasks.C3TR,
        tasks.C3Ghost,
        tasks.C3x,
        tasks.RepC3,
    )

    ch = [ch]
    layers, save, c2 = [], [], ch[-1]
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
        module_cls = getattr(nn, m[3:]) if "nn." in m else getattr(tasks, m)
        for j, arg in enumerate(args):
            if isinstance(arg, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[arg] if arg in locals() else ast.literal_eval(arg)

        n = n_ = max(round(n * depth), 1) if n > 1 else n
        if module_cls in repeatable_modules:
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = tasks.make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            if module_cls in repeat_blocks:
                args.insert(2, n)
                n = 1
        elif module_cls is tasks.AIFI:
            args = [ch[f], *args]
        elif module_cls in (tasks.HGStem, tasks.HGBlock):
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if module_cls is tasks.HGBlock:
                args.insert(4, n)
                n = 1
        elif module_cls is nn.BatchNorm2d:
            c2 = ch[f]
            args = [c2]
        elif module_cls is tasks.Concat:
            c2 = sum(ch[x] for x in f)
        elif module_cls in (tasks.Detect, tasks.Segment, tasks.Pose):
            args.append([ch[x] for x in f])
            if module_cls is tasks.Segment:
                args[2] = tasks.make_divisible(min(args[2], max_channels) * width, 8)
        elif module_cls is tasks.RTDETRDecoder:
            args.insert(1, [ch[x] for x in f])
        elif module_cls is CBAM:
            c2 = ch[f]
            kernel_size = args[0] if args else 7
            args = [c2, kernel_size]
        elif module_cls is ChannelAttention:
            c2 = ch[f]
            args = [c2]
        elif module_cls is SpatialAttention:
            c2 = ch[f]
            args = args or [7]
        elif module_cls in (BiFPNAdd2, BiFPNAdd3):
            expected = 2 if module_cls is BiFPNAdd2 else 3
            if not isinstance(f, list) or len(f) != expected:
                raise ValueError(f"{module_cls.__name__} expects {expected} inputs, got {f}")
            input_channels = [ch[x] for x in f]
            if len(set(input_channels)) != 1:
                raise ValueError(
                    f"{module_cls.__name__} requires equal channel dimensions, got {input_channels}"
                )
            c2 = input_channels[0]
            args = [c2, *args]
        else:
            c2 = ch[f]

        module = nn.Sequential(*(module_cls(*args) for _ in range(n))) if n > 1 else module_cls(*args)
        module_type = str(module_cls)[8:-2].replace("__main__.", "")
        module_cls.np = sum(x.numel() for x in module.parameters())
        module.i, module.f, module.type = i, f, module_type
        if verbose:
            tasks.LOGGER.info(f"{i:>3}{str(f):>20}{n_:>3}{module_cls.np:10.0f}  {module_type:<45}{str(args):<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(module)
        if i == 0:
            ch = []
        ch.append(c2)

    return nn.Sequential(*layers), sorted(save)


def register_custom_yolo_modules() -> None:
    """Register local modules into Ultralytics once per process."""
    if getattr(tasks, "_industrial_custom_patch_applied", False):
        return

    tasks.CBAM = CBAM
    tasks.ChannelAttention = ChannelAttention
    tasks.SpatialAttention = SpatialAttention
    tasks.BiFPNAdd2 = BiFPNAdd2
    tasks.BiFPNAdd3 = BiFPNAdd3
    tasks._industrial_original_parse_model = tasks.parse_model
    tasks.parse_model = _custom_parse_model
    tasks._industrial_custom_patch_applied = True
