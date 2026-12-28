import itertools
import sys

from tensorflow.keras.layers import (
    Conv2D, Conv3D,
    Input,
    MaxPool2D, MaxPool3D,
    Conv2DTranspose, Conv3DTranspose,
    Concatenate, BatchNormalization, Activation,
    Cropping3D, ZeroPadding3D,
)
from tensorflow.keras.models import Model
import keras.backend as K
import tensorflow as tf

from dataset_iterator.utils import ensure_multiplicity
from pix_mclass.layers import ResidualGradientLimiter, HybridThresholdL2Regularizer
from pix_mclass.window_group_norm import WindowGroupNormalization
from pix_mclass.activations import get_activation

ENCODER_SETTINGS = [
    [ # l1 = 128 -> 64
        {"filters":32},
        {"filters":32, "downscale":2, "maxpool":False}
    ],
    [  # l2 64 -> 32
        {"filters":32},
        {"filters":32, "downscale":2,"maxpool":False}
    ],
    [ # l3: 32->16
        {"filters":64, "kernel_size":5},
        {"filters":64},
        {"filters":64, "downscale":2,"maxpool":False},
    ],
    [ # l4: 16 -> 8
        {"filters":128, "kernel_size":5},
        {"filters":128},
        {"filters":256, "downscale":2,"maxpool":False}
    ]
]
FEATURE_SETTINGS = [
    {"filters":256, "kernel_size":5},
    {"filters":256},
]

DECODER_SETTINGS = [
    {"filters":32},
    {"filters":32},
    {"filters":64},
    {"filters":128}
]


def _get_layers(tridimensional_mode:bool):
    """Return (Conv, ConvTranspose, MaxPool) classes for the requested dimensionality."""
    if tridimensional_mode:
        return Conv3D, Conv3DTranspose, MaxPool3D
    return Conv2D, Conv2DTranspose, MaxPool2D


_NO_NORM = (None, False, "no_norm", "none")
_BATCH_NORM = ("batch_norm", "batch", "bn")
_WGN = ("wgn", "window_group", "window_group_norm")


def _canon_norm(normalization):
    """Lower-case string normalization specs; pass through None/False unchanged."""
    return normalization.lower() if isinstance(normalization, str) else normalization


def _is_wgn(normalization):
    return _canon_norm(normalization) in _WGN


def _norm_enabled(normalization):
    """True when ``normalization`` requests an actual layer (not no_norm/None)."""
    return _canon_norm(normalization) not in _NO_NORM


def _make_norm(normalization:str, name:str, norm_window_size=None):
    """Build a normalization layer from a ``normalization`` spec.

    ``normalization`` is one of:
      - ``"no_norm"`` / ``None`` / ``False`` -> no layer (returns ``None``)
      - ``"batch_norm"``                      -> ``BatchNormalization``
      - ``"wgn"``                             -> ``WindowGroupNormalization``

    ``WindowGroupNormalization`` (wgn) computes its statistics from the input
    itself (locally pooled, size-invariant) so — unlike BatchNormalization — it
    behaves identically at train and inference time (no moving-average
    population stats), which avoids the train/inference collapse to a uniform
    output that BN can cause in deep 3D nets. ``norm_window_size`` (int or
    per-axis tuple, e.g. ``(1, 32, 32)`` for per-Z-slice stats on anisotropic 3D
    data) is forwarded to WindowGroupNormalization; ``None`` keeps its default.
    """
    normalization = _canon_norm(normalization)
    if normalization in _NO_NORM:
        return None
    if normalization in _WGN:
        kw = {} if norm_window_size is None else {"window_size": norm_window_size}
        return WindowGroupNormalization(name=name, **kw)
    if normalization in _BATCH_NORM:
        return BatchNormalization(name=name)
    raise ValueError(
        f"Unknown normalization {normalization!r}; expected one of "
        f"'no_norm', 'batch_norm', 'wgn' (or None)."
    )


def _is_downsampling(downscale):
    """True if at least one axis is being downsampled (downscale > 1)."""
    if isinstance(downscale, (list, tuple)):
        return any(d > 1 for d in downscale)
    return downscale > 1


def _resolve_level_downscale(current_shape, n_spatial_dims:int, default:int=2):
    """Compute the downscale value for one encoder level, capped per-axis.

    ``current_shape`` is a mutable list of length ``n_spatial_dims`` whose
    entries are either an int (constrained axis size) or ``None`` (unconstrained).
    For each constrained axis whose size cannot be divided by ``default`` (too
    small, or not a multiple: skip connections would not have the same size as
    the up-sampled tensor) the per-axis downscale is forced to 1; otherwise it
    is ``default`` and the axis size is divided in place. Returns ``default`` (int) when all axes downsample
    by ``default``, otherwise a tuple of length ``n_spatial_dims``.
    """
    if current_shape is None:
        return default
    ds = []
    for ax in range(n_spatial_dims):
        sz = current_shape[ax]
        if sz is None:
            ds.append(default)
        elif sz >= default and sz % default == 0:
            ds.append(default)
            current_shape[ax] = sz // default
        else:
            ds.append(1)
    if all(d == default for d in ds):
        return default
    return tuple(ds)


def _normalize_input_shape(input_shape, n_spatial_dims:int):
    """Return a mutable per-axis size list (None for unconstrained), or None.

    ``0`` and ``None`` entries are treated as unconstrained.
    """
    if input_shape is None:
        return None
    if isinstance(input_shape, int):
        input_shape = (input_shape,) * n_spatial_dims
    assert len(input_shape) == n_spatial_dims, (
        f"input_shape must have length {n_spatial_dims} (got {len(input_shape)})"
    )
    return [None if (s is None or s == 0) else int(s) for s in input_shape]


def _resolve_kernel_size(target_kernel, current_shape, n_spatial_dims:int):
    """Cap a per-axis kernel size to fit ``current_shape``.

    A kernel ``k`` (with dilation 1) is allowed on an axis of size ``dim``
    only when ``dim >= 2 * (k - 1)``. When this fails, the kernel is reduced
    to the next-lower odd integer (``k -= 2``), with a floor of 1. Even
    target kernels are first decremented by 1 to become odd. Axes that are
    unconstrained (``None`` size) keep the requested value. Returns an int
    when all axes resolve to the same kernel, otherwise a tuple.
    """
    if current_shape is None:
        return target_kernel
    if isinstance(target_kernel, (list, tuple)):
        assert len(target_kernel) == n_spatial_dims, (
            f"kernel_size length must be {n_spatial_dims} (got {len(target_kernel)})"
        )
        per_axis = [int(k) for k in target_kernel]
    else:
        per_axis = [int(target_kernel)] * n_spatial_dims
    for ax in range(n_spatial_dims):
        sz = current_shape[ax]
        if sz is None or sz <= 0:
            continue
        ker = per_axis[ax]
        if ker > 1 and ker % 2 == 0:
            ker -= 1  # only odd kernels are allowed
        while ker > 1 and sz < 2 * (ker - 1):
            ker -= 2
        per_axis[ax] = max(1, ker)
    if all(k == per_axis[0] for k in per_axis):
        return per_axis[0]
    return tuple(per_axis)


def get_z_contractions(z_size, n_downsampling:int):
    """Contraction along Z (1, 2 or 3) of each level of a network with valid padding along Z (see ``get_model``).

    Contractions are chosen so that there is a single plane at feature level, and are performed at the first levels
    (largest first) to limit memory footprint. If ``z_size`` is not a product of at most ``n_downsampling`` factors 2 and 3,
    several planes remain at feature level: z_size / product(contractions).
    ``z_size``: number of predicted planes. None or 0: unknown, no contraction.
    """
    factors = []
    if z_size:
        for f in (3, 2):
            while z_size % f == 0 and len(factors) < n_downsampling:
                factors.append(f)
                z_size //= f
    return factors + [1] * (n_downsampling - len(factors))


def resolve_z_margin(z_margin, n_downsampling:int, z_size=None):
    """Number of planes lost on each side along Z by a network with valid padding along Z (see ``get_model``).

    A convolution with a Z-extent costs as many planes as the contraction performed by the previous levels.
    Default (None): 2
    """
    costs = _z_costs(get_z_contractions(z_size, n_downsampling))
    max_margin = sum(_n_encoder_ops(l, n_downsampling) * c for l, c in enumerate(costs))
    z_margin = 2 if z_margin is None else int(z_margin)
    if not 1 <= z_margin <= max_margin:
        raise ValueError(f"z_margin must be in range [1, {max_margin}] for a network with {n_downsampling} downsampling(s) and {z_size} predicted planes, got {z_margin}")
    return z_margin


def _n_encoder_ops(level:int, n_downsampling:int):
    """Number of convolutions of an encoder level, or of the bottleneck (level = n_downsampling)"""
    return 3 if 1 < level < n_downsampling else 2


def _z_costs(z_contractions):
    """Number of input planes that correspond to one plane at each level, bottleneck included"""
    costs = [1]
    for c in z_contractions:
        costs.append(costs[-1] * c)
    return costs


def _distribute_z_margin(z_margin:int, costs, n_ops):
    """Number of convolutions with a Z-extent at each level, so that exactly ``z_margin`` planes are lost on each side.

    Among all possibilities: convolutions are performed at as many levels as possible, then with as few convolutions as
    possible, then at the deepest levels.
    """
    best, best_score = None, None
    for n_convs in itertools.product(*[range(min(n, z_margin // c) + 1) for n, c in zip(n_ops, costs)]):
        if sum(n * c for n, c in zip(n_convs, costs)) == z_margin:
            score = (sum(n > 0 for n in n_convs), -sum(n_convs), n_convs[::-1])
            if best is None or score > best_score:
                best, best_score = n_convs, score
    assert best is not None, f"z_margin={z_margin} cannot be reached"
    return best


def _set_valid_z_kernels(blocks, z_contractions, z_margin:int):
    """Set, in place, Z-extent of the kernels so that exactly ``z_margin`` planes are lost on each side.

    ``blocks``: settings of the encoder levels followed by those of the bottleneck. A convolution with a Z-extent loses one plane
    on each side: its kernel size is 3 along Z, or stride + 2 if it performs the contraction. Without Z-extent, kernel size is
    equal to stride so that all planes are used and none is lost.
    """
    n_convs = _distribute_z_margin(z_margin, _z_costs(z_contractions), [len(b) for b in blocks])
    for block, n_conv in zip(blocks, n_convs):
        for i, op in enumerate(block):
            _, ky, kx = _ds_per_axis(op["kernel_size"], 3)
            op["kernel_size"] = (_z_stride(op) + (2 if i < n_conv else 0), ky, kx)
            op["z_valid"] = True


def _z_stride(op):
    """Stride along Z of the convolution"""
    return 1 if op.get("maxpool", False) else _ds_per_axis(op.get("downscale", 1), 3)[0]


def _z_loss(ops):
    """Number of planes lost on each side by successive convolutions of the same level with valid padding along Z"""
    return sum((op["kernel_size"][0] - _z_stride(op)) // 2 for op in ops if op.get("z_valid", False))


def _z_crops(encoder_settings, feature_settings):
    """Number of planes to remove on each side of the residual of each level, so that they correspond to the planes of the decoder"""
    crops = []
    margin = _z_loss(feature_settings) # margin at the input of the next level
    for parameters in reversed(encoder_settings):
        margin *= _ds_per_axis(parameters[-1].get("downscale", 1), 3)[0] if any(op.get("z_valid", False) for op in parameters) else 1
        r = _residual_op_index(parameters) + 1
        crops.insert(0, margin + _z_loss(parameters[r:]))
        margin += _z_loss(parameters)
    return crops


def _residual_op_index(parameters):
    """Index of the operation whose output is the residual of an encoder block, -1 for the feature block (no downscale parameter).

    A level whose downscale is 1 along all axes (none can be divided by two) also has a residual.
    """
    if "downscale" not in parameters[-1]:
        return -1
    return len(parameters) - 1 if parameters[-1].get("maxpool", False) else len(parameters) - 2


def _ds_per_axis(downscale, n_spatial_dims:int):
    """Expand a downscale value (int or per-axis tuple) to a per-axis int list."""
    if isinstance(downscale, (list, tuple)):
        return [int(d) for d in downscale]
    return [int(downscale)] * n_spatial_dims


def _window_per_axis(window_size, n_spatial_dims:int):
    """Expand a window_size (int or per-axis tuple) to a per-axis int list, or None."""
    if window_size is None:
        return None
    if isinstance(window_size, (list, tuple)):
        assert len(window_size) == n_spatial_dims, (
            f"norm_window_size length must be {n_spatial_dims} (got {len(window_size)})"
        )
        return [int(w) for w in window_size]
    return [int(window_size)] * n_spatial_dims


def get_model(architecture_type:str, n_classes:int, n_inputs:int=1, n_input_channels:int=1, l2_reg:float=1e-4, normalization:str=None, activation:str="dscrelu32", tridimensional_mode:bool=False, input_shape=None, norm_window_size=None, norm_window_scaling:bool=True, normalization_scope:str="all", z_padding:str="same", z_margin:int=None, **kwargs):
    """Build a segmentation model.

    Parameters
    ----------
    input_shape : int, tuple/list of int, or None
        Optional spatial shape (no batch / no channels) used **only** to cap
        the per-axis downscale of each encoder level. Entries set to ``None``
        or ``0`` are treated as unconstrained. Length must match
        ``n_spatial_dims`` (2 by default, 3 when ``tridimensional_mode``).
    normalization : {"no_norm", "batch_norm", "wgn"} or None
        Normalization layer used after convolutions. ``None`` -> ``"wgn"`` in 3D,
        ``"batch_norm"`` in 2D. ``"wgn"`` (WindowGroupNormalization) is recommended
        for 3D because it is statistics-stable between train and inference (no
        moving-average population stats), avoiding the uniform-output collapse that
        BatchNormalization can cause in deep 3D nets. The legacy boolean
        ``batch_norm`` kwarg is still accepted (``True`` -> ``"batch_norm"``,
        ``False`` -> ``"no_norm"``) but ``normalization`` takes precedence.
    norm_window_size : int, tuple/list or None
        Spatial window for WindowGroupNormalization, interpreted as the window at
        the **bottleneck** (deepest / lowest-resolution) level. ``None`` ->
        defaults to the spatial size at the feature/bottleneck level (derived from
        ``input_shape``), i.e. a global window at the bottleneck that, with
        ``norm_window_scaling`` on, stays global at every level. Requires
        ``input_shape`` to be (fully) provided; if it is not and ``norm_window_size``
        is also ``None``, a ``ValueError`` is raised (the window cannot be derived).
    norm_window_scaling : bool
        When ``True`` (default), the WGN window is scaled up at the shallower
        encoder/decoder levels by the per-axis cumulative downscale factor between
        that level and the bottleneck, so every level normalizes over the same
        physical receptive region (``norm_window_size`` being the size at the
        bottleneck). When ``False``, the same ``norm_window_size`` is used verbatim
        at every level (legacy behavior).
    normalization_scope : {"all", "per_block", "resample", "none"}
        Which convolutions get a normalization layer:
          - ``"all"`` (default): every norm-eligible conv (residual ops are always
            skipped to keep the skip path clean). Matches the nnU-Net recipe.
          - ``"per_block"``: a single norm per block, at the block *entry* (the first
            non-residual conv; the decoder up-conv when present). ConvNeXt-style.
          - ``"resample"``: a single norm per block, at the resolution *transition*
            (the encoder conv that feeds the down-sampling; the decoder up-conv).
          - ``"none"``: no normalization anywhere.
    z_padding : {"same", "valid"}
        Padding along the Z axis (3D only). With ``"valid"``, no padding is performed along Z: the output has
        ``2 * z_margin`` planes less than the input, and each predicted plane only depends on the
        ``z_margin`` planes located on each side of its block (planes that are contracted together), whatever the number of planes of the input.
        Contraction along Z (1, 2 or 3 at each level) is set according to ``input_shape`` so that there is a single plane
        at feature level, see ``get_z_contractions``: the number of predicted planes must be a multiple of the total contraction.
        Padding along Y and X is always ``"same"``.
        ``input_shape`` is then the shape of the **output**: the input has ``2 * z_margin`` more planes.
    z_margin : int or None
        Only used when ``z_padding`` is ``"valid"``: number of planes lost on each side. Convolutions with a Z-extent are
        distributed among levels accordingly (see ``_distribute_z_margin``). ``None``: 2.
    """
    z_valid = str(z_padding).lower() == "valid"
    if not z_valid and str(z_padding).lower() != "same":
        raise ValueError(f"z_padding must be either 'same' or 'valid', got {z_padding!r}")
    if z_valid and not tridimensional_mode:
        raise ValueError("z_padding='valid' is only available in 3D")
    # Backward compatibility: honor the legacy boolean ``batch_norm`` kwarg when
    # ``normalization`` was not given explicitly.
    legacy_batch_norm = kwargs.pop("batch_norm", None)
    if normalization is None and legacy_batch_norm is not None:
        normalization = "batch_norm" if legacy_batch_norm else "no_norm"
    if normalization == "no_norm":
        normalization_scope = "none"
    # Default normalization: WindowGroupNorm in 3D (train/inference stable), BatchNorm in 2D.
    if normalization is None:
        normalization = "wgn" if tridimensional_mode else "batch_norm"
    normalization = _canon_norm(normalization)
    print(f"normalization: {normalization} scope: {normalization_scope}, activation: {activation}", flush=True)
    if architecture_type.lower() == "unet":
        filters = int(kwargs.get("filters", 256))
        min_filters = int(kwargs.get("filters_min", 32))
        n_downsampling = int(kwargs.get("n_downsampling", 4))
        maxpool = kwargs.get("maxpool", False)
        n_spatial_dims = 3 if tridimensional_mode else 2
        current_shape = _normalize_input_shape(input_shape, n_spatial_dims)
        if z_valid:
            z_size = None if current_shape is None else current_shape[0]
            z_contractions = get_z_contractions(z_size, n_downsampling)
            z_margin = resolve_z_margin(z_margin, n_downsampling, z_size)
            # size 1 along Z in the settings: Z-extent of kernels and contractions along Z are set separately (_set_valid_z_kernels, get_z_contractions).
            # Statistics of WGN are computed per plane, otherwise predictions would depend on the number of planes of the input
            current_shape = [1, None, None] if current_shape is None else [1] + current_shape[1:]

        # Snapshot of the spatial shape at the input of each encoder level
        # (= the output shape of the matching decoder level).
        shapes_per_level = []
        level_downscales = []
        decoder_settings = []
        encoder_settings = []
        for l in range(n_downsampling):
            shapes_per_level.append(list(current_shape) if current_shape is not None else None)
            current_filters = max(min_filters, int(filters / 2**(n_downsampling - l)))
            ker3 = _resolve_kernel_size(3, current_shape, n_spatial_dims)
            ker5 = _resolve_kernel_size(5, current_shape, n_spatial_dims)
            encoder_level = []
            if _n_encoder_ops(l, n_downsampling) > 2:
                encoder_level.append({"filters":current_filters, "kernel_size":ker5})
            encoder_level.append({"filters": current_filters, "kernel_size":ker3})
            mul = 2 if l == n_downsampling-1 else 1
            level_downscale = _resolve_level_downscale(current_shape, n_spatial_dims, default=2)
            level_downscales.append(level_downscale) # without contraction along Z if z_valid: window of WGN is not scaled along Z
            if z_valid:
                level_downscale = tuple([z_contractions[l]] + _ds_per_axis(level_downscale, 3)[1:])
            encoder_level.append({"filters":current_filters * mul, "kernel_size":ker3, "downscale":level_downscale, "maxpool":maxpool})
            encoder_settings.append(encoder_level)

        # Bottleneck at the deepest spatial shape
        ker5_btl = _resolve_kernel_size(5, current_shape, n_spatial_dims)
        ker3_btl = _resolve_kernel_size(3, current_shape, n_spatial_dims)
        feature_settings = [
            {"filters": filters, "kernel_size": ker5_btl},
            {"filters": filters, "kernel_size": ker3_btl},
        ]
        if z_valid:
            _set_valid_z_kernels(encoder_settings + [feature_settings], z_contractions, z_margin)
            z_feature = z_size // _z_costs(z_contractions)[-1] if z_size else None
            print(f"valid padding along Z: {z_margin} planes are lost on each side. contraction along Z: {z_contractions}")
            if z_size and z_feature > 1:
                print(f"WARNING: {z_feature} planes at feature level: number of predicted planes ({z_size}) should be a product of at most {n_downsampling} factors 2 and 3")
        print("shape at feature level: ", [z_feature] + current_shape[1:] if z_valid else current_shape)
        # Default WGN window = the spatial size at the feature/bottleneck level.
        # This needs a (fully) known feature-level shape, i.e. a provided input_shape;
        # otherwise the window cannot be derived and must be given explicitly.
        if _is_wgn(normalization) and normalization_scope not in ("none", "no_norm") and norm_window_size is None:
            if current_shape is None or any(s is None for s in current_shape):
                raise ValueError(
                    "norm_window_size must be provided when input_shape is not (fully) provided: "
                    "with WindowGroupNormalization the default window is derived from the "
                    "feature-level (bottleneck) spatial size, which requires a known input_shape."
                )
            norm_window_size = tuple(int(s) for s in current_shape)
        # Decoder convs run at the resolution of their matching encoder level input
        for l in range(n_downsampling):
            shape_l = shapes_per_level[l]
            current_filters = max(min_filters, int(filters / 2**(n_downsampling - l)))
            decoder_settings.append({
                "filters": current_filters,
                "kernel_size": _resolve_kernel_size(3, shape_l, n_spatial_dims),
                "z_valid": z_valid,
            })

        # Scale the WGN window per level: norm_window_size is the window at the
        # bottleneck; at each shallower level it is multiplied by the per-axis
        # cumulative downscale factor between that level and the bottleneck, so the
        # normalized region covers the same physical extent at every resolution.
        base_ws = _window_per_axis(norm_window_size, n_spatial_dims)
        if norm_window_scaling and base_ws is not None:
            for l in range(n_downsampling):
                factor = [1] * n_spatial_dims
                for k in range(l, n_downsampling):  # downscales from level l down to bottleneck
                    ds = _ds_per_axis(level_downscales[k], n_spatial_dims)
                    factor = [factor[a] * ds[a] for a in range(n_spatial_dims)]
                window_l = tuple(base_ws[a] * factor[a] for a in range(n_spatial_dims))
                for op in encoder_settings[l]:
                    op["norm_window_size"] = window_l
                decoder_settings[l]["norm_window_size"] = window_l
            # bottleneck (feature_settings) keeps the unscaled base window (factor 1),
            # supplied via the norm_window_size argument forwarded to get_unet.

        # Output Conv runs at the input resolution
        output_shape = shapes_per_level[0] if shapes_per_level else current_shape
        output_kernel_size = _resolve_kernel_size(3, output_shape, n_spatial_dims)

        return get_unet(
            n_classes,
            n_inputs=n_inputs, n_input_channels=n_input_channels,
            encoder_settings=encoder_settings, feature_settings=feature_settings,
            decoder_settings=decoder_settings,
            skip_omit=kwargs.get("skip_omit", None),
            l2_reg=l2_reg, activation=activation,
            normalization=normalization, norm_window_size=norm_window_size,
            normalization_scope=normalization_scope,
            tridimensional_mode=tridimensional_mode,
            output_kernel_size=output_kernel_size,
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture_type}")

def get_unet(n_classes, n_inputs=1, n_input_channels=1, encoder_settings = ENCODER_SETTINGS, feature_settings= FEATURE_SETTINGS, decoder_settings=DECODER_SETTINGS, skip_sg=False, skip_omit=None, l2_reg:float=1e-4, activation="dscrelu32", normalization:str="batch_norm", norm_window_size=None, normalization_scope:str="all", tridimensional_mode:bool=False, output_kernel_size=3, name = "unet", input_name = "unet_input"):
    assert len(encoder_settings)==len(decoder_settings), "encoder and decoder must have same depth"
    n_spatial_dims = 3 if tridimensional_mode else 2
    keras_input_shape = (None,) * n_spatial_dims + (n_input_channels,)
    Conv, _, _ = _get_layers(tridimensional_mode)
    if n_inputs == 1:
        input = Input(shape=keras_input_shape, name=input_name)
        inputs = input
    else:
        if isinstance(input_name, str):
            input_name = [input_name+str(i) for i in range(n_inputs)]
        assert len(input_name) == n_inputs
        inputs = [Input(shape=keras_input_shape, name=input_name[i]) for i in range(n_inputs)]
        input = Concatenate(axis=-1)(inputs)
    if skip_sg==True:
        skip_sg = [i for i in range(len(ENCODER_SETTINGS))]
    elif skip_sg==False or skip_sg is None:
        skip_sg = []
    elif isinstance(skip_sg, int):
        skip_sg = [skip_sg]
    assert isinstance(skip_sg, (list, tuple)), "invalid argument: skip_sg should be either bool, None, int or tuple/list of int"
    if skip_omit is None:
        skip_omit = []
    elif isinstance(skip_omit, int):
        skip_omit = [skip_omit]
    assert isinstance(skip_omit, (list, tuple)), "invalid argument: skip_omit should be either None, int or tuple/list of int"
    residuals = []
    downsample_size = []
    for d, parameters in enumerate(encoder_settings):
        down, residual, down_size = encoder_block(input if d == 0 else down, parameters, d, len(encoder_settings), def_l2_reg=l2_reg, def_activation=activation, def_normalization=normalization, norm_window_size=norm_window_size, def_normalization_scope=normalization_scope, tridimensional_mode=tridimensional_mode)
        if d in skip_sg:
            residual = K.stop_gradient(residual)
        residuals.append(residual)
        downsample_size.append(down_size)
    up = encoder_block(down, feature_settings, len(encoder_settings), len(encoder_settings), def_l2_reg=l2_reg, def_activation=activation, def_normalization=normalization, norm_window_size=norm_window_size, def_normalization_scope=normalization_scope, tridimensional_mode=tridimensional_mode)
    # valid padding along Z: residuals are cropped to the Z-size of the features
    z_crops = _z_crops(encoder_settings, feature_settings) if tridimensional_mode else [0] * len(encoder_settings)
    for d, crop in enumerate(z_crops):
        if crop > 0 and d not in skip_omit:
            residuals[d] = Cropping3D(((crop, crop), (0, 0), (0, 0)), name=f"encoder{d}_res_crop")(residuals[d])
    for d in range(len(decoder_settings)-1, -1, -1):
        up=decoder_block(up, None if d in skip_omit else residuals[d], decoder_settings[d], downsample_size[d], d, def_l2_reg=l2_reg, def_activation=activation, def_normalization=normalization, norm_window_size=norm_window_size, def_normalization_scope=normalization_scope, tridimensional_mode=tridimensional_mode)

    output = Conv(n_classes, kernel_size=output_kernel_size, padding='same', dtype="float32", activation="softmax", name=f"output_conv")(up) # force float32 computation for softmax & loss precision
    return Model(inputs, output, name=name)

def encoder_block(input, parameters, l_idx, total_layers, def_l2_reg:float=1e-4, def_activation="dscrelu32", def_normalization:str="batch_norm", norm_window_size=None, def_normalization_scope:str="all", tridimensional_mode:bool=False):
    Conv, _, MaxPool = _get_layers(tridimensional_mode)
    x = input
    res_idx = _residual_op_index(parameters)
    # Select which (non-residual) convs get a norm layer, per normalization_scope.
    non_res = [i for i in range(len(parameters)) if i != res_idx]
    if def_normalization_scope in ("none", "no_norm"):  # no normalization anywhere
        norm_idx = set()
    elif def_normalization_scope == "per_block":    # one norm, at block entry (first conv)
        norm_idx = {non_res[0]} if non_res else set()
    elif def_normalization_scope == "resample":     # one norm, at the conv feeding the down-sample
        norm_idx = {non_res[-1]} if non_res else set()
    else:                                           # "all"
        norm_idx = set(non_res)
    for i, params in enumerate(parameters):
        name = f"encoder{l_idx}_op{i}" if l_idx<total_layers else f"features_op{i}"
        downsample = params.get("downscale", 1)
        maxpool = params.get("maxpool", False)
        residual = i == res_idx
        # residual ops are never normalized; otherwise build the configured norm layer
        # only at the conv(s) selected by normalization_scope.
        norm_layer = _make_norm(params.get("normalization", def_normalization), name+"_norm", params.get("norm_window_size", norm_window_size)) if i in norm_idx else None
        use_norm = norm_layer is not None
        activation = get_activation(params.get("activation", def_activation))
        assert not _is_downsampling(downsample) or i == len(parameters)-1, "downscale > 1 must be on last convolution"
        l2_reg = params.get("l2_reg", def_l2_reg)
        ker_reg, bias_reg = get_regularizers(l2_reg)
        kernel_size = params.get("kernel_size", 3)
        z_valid = params.get("z_valid", False) and kernel_size[0] > 1
        if z_valid: # same padding along Y and X only (as performed by tensorflow when size is a multiple of stride)
            pad = [max(0, k - s) for k, s in zip(kernel_size[1:], [1, 1] if maxpool else _ds_per_axis(downsample, 3)[1:])]
            x = ZeroPadding3D(((0, 0),) + tuple((p // 2, p - p // 2) for p in pad), name=name+"_pad")(x)
        x = Conv(filters=params["filters"], kernel_size=kernel_size, padding='valid' if z_valid else 'same',
                   kernel_initializer=get_kernel_initializer(activation),
                   kernel_regularizer=ker_reg, bias_regularizer=bias_reg,
                   activation=None if use_norm else activation, strides = 1 if maxpool else downsample,
                   name=name)(x)
        if use_norm:
            x = norm_layer(x)
            x = Activation(activation, name=name+"_act")(x)
        if residual:
            res, x = ResidualGradientLimiter(max_ratio=1., name=f"encoder{l_idx}_res_grad_limiter")( x )
        if _is_downsampling(downsample) and maxpool:
            x = MaxPool(pool_size = downsample, name=f"encoder{l_idx}_mp")(x)
    downsample = parameters[-1].get("downscale", 1)
    if l_idx < total_layers: # encoder level. no axis is down-sampled if none can be divided by two
        return x, res, downsample
    else:
        return x

def decoder_block(input, residual, params, stride, l_idx, def_l2_reg:float=1e-4, def_activation="dscrelu32", def_normalization:str="batch_norm", norm_window_size=None, def_normalization_scope:str="all", tridimensional_mode:bool=False):
    Conv, ConvTranspose, _ = _get_layers(tridimensional_mode)
    ker_reg, bias_reg = get_regularizers(params.get("l2_reg", def_l2_reg))
    normalization = params.get("normalization", def_normalization)
    norm_on = _norm_enabled(normalization)
    scope = params.get("normalization_scope", def_normalization_scope)
    win = params.get("norm_window_size", norm_window_size)
    activation =  get_activation(params.get("activation", def_activation))
    stride = ensure_multiplicity(3 if tridimensional_mode else 2, stride)
    has_up = any(s != 1 for s in stride)
    # Which decoder convs get a norm, per normalization_scope. The up-conv is the
    # resolution transition; op2 is the block's output conv. (op1 is never normalized.)
    if scope in ("none", "no_norm"):                # no normalization anywhere
        norm_up = False
        norm_op2 = False
    else:
        norm_up = norm_on and has_up
        if scope == "all":
            norm_op2 = norm_on
        elif scope == "per_block":
            norm_op2 = norm_on and not has_up   # one norm: up-conv if present, else op2
        else:  # "resample": norm only the up-conv (no up-conv -> no norm in this block)
            norm_op2 = False
    if has_up:
        # 3D: no extent along axes that are not up-sampled, otherwise planes would be mixed with only one of their neighbors
        # valid padding along Z: no overlap between up-sampled blocks, as there would be border effects
        up_kernel = [1 if tridimensional_mode and s == 1 else s * 2 for s in stride]
        if params.get("z_valid", False):
            up_kernel[0] = stride[0]
        x = ConvTranspose(params["filters"], kernel_size=up_kernel, strides=stride, padding='same',
                             kernel_initializer=get_kernel_initializer(activation),
                             kernel_regularizer=ker_reg, bias_regularizer=bias_reg,
                             activation=None if norm_up else activation, name=f"decoder{l_idx}_upConv")(input)
        if norm_up:
            x = _make_norm(normalization, f"decoder{l_idx}_upConv_bn", win)(x)
            x = Activation(activation, name=f"decoder{l_idx}_upConv_act")(x)
    else:
        x = input

    if residual is not None:
        x = Concatenate(axis=-1, name = f"decoder{l_idx}_resConcat")([residual, x])

    x = Conv(filters=params["filters"], kernel_size=params.get("kernel_size", 3), padding='same',
                  kernel_initializer = get_kernel_initializer(activation),
                  kernel_regularizer=ker_reg, bias_regularizer=bias_reg,
                  activation=activation, name=f"decoder{l_idx}_op1")(x)
    x = Conv(filters=params["filters"], kernel_size=params.get("kernel_size", 3),
                  kernel_initializer=get_kernel_initializer(activation),
                  kernel_regularizer=ker_reg, bias_regularizer=bias_reg,
                  padding='same', activation=None if norm_op2 else activation, name=f"decoder{l_idx}_op2")(x)
    if norm_op2:
        x = _make_norm(normalization, f"decoder{l_idx}_op2_bn", win)(x)
        x = Activation(activation, name=f"decoder{l_idx}_op2_act")(x)
    return x

def get_regularizers(l2_reg:float):
    ker_reg = HybridThresholdL2Regularizer(elementwise_strength=l2_reg, directional_strength=l2_reg * 10) if l2_reg > 0 else None
    bias_reg = HybridThresholdL2Regularizer(elementwise_strength=l2_reg, directional_strength=0) if l2_reg > 0 else None
    return ker_reg, bias_reg

def get_kernel_initializer(activation:str):
    return "glorot_uniform"
