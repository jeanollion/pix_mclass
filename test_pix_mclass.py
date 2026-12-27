"""Unit tests for pix_mclass — covers 2D and 3D segmentation paths.

Run with::

    python -m unittest test_pix_mclass

The test classes exercise:

* :class:`TestUNet2D` / :class:`TestUNet3D` — model construction and
  forward-pass shape correctness for 2D and 3D U-Net variants.
* :class:`TestGetModelDispatch` — the ``get_model`` factory dispatches to
  2D / 3D variants based on ``tridimensional_mode``.
* :class:`TestGetIterator` — the training iterator forwards
  ``tridimensional_mode`` to :class:`MultiChannelIterator` as
  ``n_spatial_dims=3``.
* :class:`TestAnisotropicDownscale` — encoder accepts a per-axis
  ``downscale`` tuple and the model still round-trips spatial shapes.
* :class:`TestInputShapeCap` — the ``input_shape`` argument of
  ``get_model`` caps per-axis downscale.
* :class:`TestTemperedFocalCrossEntropySparse` — the sparse-label path of
  ``TemperedFocalCrossEntropy`` agrees with the dense one-hot path and is
  symmetric across classes.
"""

from pathlib import Path
import os
import sys
import unittest

# Suppress GPU usage during tests
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Make sibling packages importable (mirrors the layout in ``test.py``)
_PATH_ROOT = Path(__file__).resolve().parents[1]
for _p in ("dataset_iterator", "pix_mclass"):
    _path = _PATH_ROOT.joinpath(_p)
    if _path.exists():
        sys.path.insert(0, str(_path))

import numpy as np

try:
    import tensorflow as tf
except ImportError:  # pragma: no cover - tensorflow is a required runtime dep
    tf = None

from pix_mclass.losses import (
    TemperedFocalCrossEntropy,
    get_weighted_sparse_categorical_tempered_focal_loss,
)
from pix_mclass.unet import (
    get_model,
    get_unet,
    encoder_block,
    decoder_block,
    _is_downsampling,
    _normalize_input_shape,
    _resolve_level_downscale,
    _resolve_kernel_size,
    resolve_z_margin,
    get_z_contractions,
    _distribute_z_margin,
    _n_encoder_ops,
    _z_costs,
)


@unittest.skipIf(tf is None, "tensorflow is required for U-Net tests")
class TestUNet2D(unittest.TestCase):
    """Verify 2D U-Net construction and forward pass."""

    n_classes = 3
    n_input_channels = 1
    spatial = (32, 32)

    def _build(self, **overrides):
        kwargs = dict(
            n_classes=self.n_classes,
            n_input_channels=self.n_input_channels,
            n_downsampling=2,
            filters=32,
            filters_min=16,
            tridimensional_mode=False,
        )
        kwargs.update(overrides)
        return get_model("unet", **kwargs)

    def test_input_rank_is_4(self):
        model = self._build()
        self.assertEqual(len(model.input.shape), 4, "2D model expects (B, H, W, C)")
        self.assertEqual(model.input.shape[-1], self.n_input_channels)

    def test_output_rank_and_classes(self):
        model = self._build()
        self.assertEqual(len(model.output.shape), 4)
        self.assertEqual(model.output.shape[-1], self.n_classes)

    def test_no_3d_layers(self):
        model = self._build()
        for layer in model.layers:
            self.assertNotIsInstance(layer, tf.keras.layers.Conv3D)
            self.assertNotIsInstance(layer, tf.keras.layers.Conv3DTranspose)
            self.assertNotIsInstance(layer, tf.keras.layers.MaxPool3D)

    def test_forward_pass_shape(self):
        model = self._build()
        x = np.random.rand(2, *self.spatial, self.n_input_channels).astype(np.float32)
        y = model(x, training=False).numpy()
        self.assertEqual(y.shape, (2, *self.spatial, self.n_classes))
        self.assertTrue(np.all(y >= 0))
        np.testing.assert_allclose(y.sum(axis=-1), 1.0, atol=1e-4)


@unittest.skipIf(tf is None, "tensorflow is required for U-Net tests")
class TestUNet3D(unittest.TestCase):
    """Verify 3D U-Net construction and forward pass."""

    n_classes = 2
    n_input_channels = 1
    spatial = (16, 16, 16)

    def _build(self, **overrides):
        kwargs = dict(
            n_classes=self.n_classes,
            n_input_channels=self.n_input_channels,
            n_downsampling=2,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=self.spatial,  # 3D defaults to WGN -> needs a known feature-level size
        )
        kwargs.update(overrides)
        return get_model("unet", **kwargs)

    def test_input_rank_is_5(self):
        model = self._build()
        self.assertEqual(len(model.input.shape), 5, "3D model expects (B, D, H, W, C)")
        self.assertEqual(model.input.shape[-1], self.n_input_channels)

    def test_output_rank_and_classes(self):
        model = self._build()
        self.assertEqual(len(model.output.shape), 5)
        self.assertEqual(model.output.shape[-1], self.n_classes)

    def test_no_2d_conv_layers(self):
        model = self._build()
        for layer in model.layers:
            self.assertNotIsInstance(layer, tf.keras.layers.Conv2D)
            self.assertNotIsInstance(layer, tf.keras.layers.Conv2DTranspose)
            self.assertNotIsInstance(layer, tf.keras.layers.MaxPool2D)

    def test_uses_3d_layers(self):
        model = self._build()
        has_conv3d = any(isinstance(l, tf.keras.layers.Conv3D) for l in model.layers)
        has_conv3d_t = any(isinstance(l, tf.keras.layers.Conv3DTranspose) for l in model.layers)
        self.assertTrue(has_conv3d, "3D model should contain Conv3D layers")
        self.assertTrue(has_conv3d_t, "3D model should contain Conv3DTranspose layers")

    def test_forward_pass_shape(self):
        model = self._build()
        x = np.random.rand(1, *self.spatial, self.n_input_channels).astype(np.float32)
        y = model(x, training=False).numpy()
        self.assertEqual(y.shape, (1, *self.spatial, self.n_classes))
        np.testing.assert_allclose(y.sum(axis=-1), 1.0, atol=1e-4)

    def test_maxpool_variant(self):
        model = self._build(maxpool=True)
        has_mp = any(isinstance(l, tf.keras.layers.MaxPool3D) for l in model.layers)
        self.assertTrue(has_mp, "maxpool=True must yield MaxPool3D layers in 3D mode")


@unittest.skipIf(tf is None, "tensorflow is required for U-Net tests")
class TestGetModelDispatch(unittest.TestCase):
    """Lower-level dispatch checks on the layer-builder helpers."""

    def test_unknown_architecture_raises(self):
        with self.assertRaises(ValueError):
            get_model("not_an_arch", n_classes=2, tridimensional_mode=False)

    def test_get_unet_2d_default(self):
        model = get_unet(
            n_classes=2,
            encoder_settings=[[{"filters": 8}, {"filters": 8, "downscale": 2, "maxpool": False}]],
            feature_settings=[{"filters": 8}],
            decoder_settings=[{"filters": 8}],
            tridimensional_mode=False,
        )
        self.assertEqual(len(model.input.shape), 4)

    def test_get_unet_3d(self):
        model = get_unet(
            n_classes=2,
            encoder_settings=[[{"filters": 8}, {"filters": 8, "downscale": 2, "maxpool": False}]],
            feature_settings=[{"filters": 8}],
            decoder_settings=[{"filters": 8}],
            tridimensional_mode=True,
        )
        self.assertEqual(len(model.input.shape), 5)

    def test_wgn_without_input_shape_raises(self):
        # WGN derives its window from the feature-level size; without input_shape it must error.
        with self.assertRaises(ValueError):
            get_model("unet", n_classes=2, n_downsampling=2, filters=16, filters_min=8,
                      tridimensional_mode=True, normalization="wgn")
        # but providing input_shape (or an explicit window) is fine
        get_model("unet", n_classes=2, n_downsampling=2, filters=16, filters_min=8,
                  tridimensional_mode=True, normalization="wgn", input_shape=(16, 16, 16))
        get_model("unet", n_classes=2, n_downsampling=2, filters=16, filters_min=8,
                  tridimensional_mode=True, normalization="wgn", norm_window_size=(1, 4, 4))

    def test_multi_input_3d(self):
        model = get_model(
            "unet",
            n_classes=2,
            n_inputs=2,
            n_input_channels=1,
            n_downsampling=2,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(16, 16, 16),  # 3D defaults to WGN -> needs a known feature-level size
        )
        self.assertEqual(len(model.inputs), 2)
        for inp in model.inputs:
            self.assertEqual(len(inp.shape), 5)


# ---------------------------------------------------------------------------
# Anisotropic downscale (per-axis tuple) tests
# ---------------------------------------------------------------------------


@unittest.skipIf(tf is None, "tensorflow is required for U-Net tests")
class TestAnisotropicDownscale(unittest.TestCase):
    """Encoder/decoder accept tuple ``downscale`` differing across axes."""

    @staticmethod
    def _exact_type_layers(model, layer_cls):
        # Conv2DTranspose subclasses Conv2D in TF — use exact type checks
        return [l for l in model.layers if type(l) is layer_cls]

    def test_2d_anisotropic_strides(self):
        # downscale 1 on axis 0, 2 on axis 1
        encoder_settings = [
            [
                {"filters": 8},
                {"filters": 8, "downscale": (1, 2), "maxpool": False},
            ]
        ]
        model = get_unet(
            n_classes=2,
            encoder_settings=encoder_settings,
            feature_settings=[{"filters": 8}],
            decoder_settings=[{"filters": 8}],
        )
        # The single strided Conv2D should have strides (1, 2)
        strided = [
            l for l in self._exact_type_layers(model, tf.keras.layers.Conv2D)
            if l.strides != (1, 1)
        ]
        self.assertEqual(len(strided), 1)
        self.assertEqual(strided[0].strides, (1, 2))
        # Decoder Conv2DTranspose mirrors with strides (1, 2)
        upsamplers = self._exact_type_layers(model, tf.keras.layers.Conv2DTranspose)
        self.assertEqual(len(upsamplers), 1)
        self.assertEqual(upsamplers[0].strides, (1, 2))

    def test_3d_anisotropic_strides(self):
        # Common biomedical case: don't downsample Z, only XY
        encoder_settings = [
            [
                {"filters": 8},
                {"filters": 8, "downscale": (1, 2, 2), "maxpool": False},
            ]
        ]
        model = get_unet(
            n_classes=2,
            encoder_settings=encoder_settings,
            feature_settings=[{"filters": 8}],
            decoder_settings=[{"filters": 8}],
            tridimensional_mode=True,
        )
        strided = [
            l for l in self._exact_type_layers(model, tf.keras.layers.Conv3D)
            if l.strides != (1, 1, 1)
        ]
        self.assertEqual(len(strided), 1)
        self.assertEqual(strided[0].strides, (1, 2, 2))
        upsamplers = self._exact_type_layers(model, tf.keras.layers.Conv3DTranspose)
        self.assertEqual(len(upsamplers), 1)
        self.assertEqual(upsamplers[0].strides, (1, 2, 2))

    def test_3d_anisotropic_forward_pass(self):
        encoder_settings = [
            [{"filters": 4}, {"filters": 4, "downscale": (1, 2, 2), "maxpool": False}],
            [{"filters": 8}, {"filters": 8, "downscale": (1, 2, 2), "maxpool": False}],
        ]
        model = get_unet(
            n_classes=2,
            encoder_settings=encoder_settings,
            feature_settings=[{"filters": 8}],
            decoder_settings=[{"filters": 4}, {"filters": 8}],
            tridimensional_mode=True,
        )
        # Z axis is preserved end-to-end; XY is downsampled by 4 then upsampled
        x = np.random.rand(1, 3, 16, 16, 1).astype(np.float32)
        y = model(x, training=False).numpy()
        self.assertEqual(y.shape, (1, 3, 16, 16, 2))

    def test_2d_anisotropic_with_maxpool(self):
        encoder_settings = [
            [
                {"filters": 8},
                {"filters": 8, "downscale": (2, 1), "maxpool": True},
            ]
        ]
        model = get_unet(
            n_classes=2,
            encoder_settings=encoder_settings,
            feature_settings=[{"filters": 8}],
            decoder_settings=[{"filters": 8}],
        )
        mps = self._exact_type_layers(model, tf.keras.layers.MaxPool2D)
        self.assertEqual(len(mps), 1)
        self.assertEqual(mps[0].pool_size, (2, 1))

    def test_is_downsampling_helper(self):
        self.assertFalse(_is_downsampling(1))
        self.assertTrue(_is_downsampling(2))
        self.assertFalse(_is_downsampling((1, 1)))
        self.assertFalse(_is_downsampling((1, 1, 1)))
        self.assertTrue(_is_downsampling((1, 2)))
        self.assertTrue(_is_downsampling((1, 2, 1)))


# ---------------------------------------------------------------------------
# input_shape -> downscale capping tests
# ---------------------------------------------------------------------------


@unittest.skipIf(tf is None, "tensorflow is required for U-Net tests")
class TestInputShapeCap(unittest.TestCase):
    """``input_shape`` caps per-axis downscale in encoder levels."""

    # ---- pure-logic tests on the helpers (no model build) -------------------

    def test_normalize_input_shape_none(self):
        self.assertIsNone(_normalize_input_shape(None, 2))

    def test_normalize_input_shape_int_broadcast(self):
        self.assertEqual(_normalize_input_shape(64, 3), [64, 64, 64])

    def test_normalize_input_shape_zero_is_unconstrained(self):
        self.assertEqual(_normalize_input_shape((0, 64, 64), 3), [None, 64, 64])

    def test_normalize_input_shape_none_in_tuple(self):
        self.assertEqual(_normalize_input_shape((None, 64, 64), 3), [None, 64, 64])

    def test_normalize_input_shape_wrong_length_raises(self):
        with self.assertRaises(AssertionError):
            _normalize_input_shape((64, 64), 3)

    def test_resolve_level_downscale_unconstrained_returns_int(self):
        shape = None
        ds = _resolve_level_downscale(shape, 3, default=2)
        self.assertEqual(ds, 2)

    def test_resolve_level_downscale_all_above_threshold_returns_int(self):
        shape = [64, 64, 64]
        ds = _resolve_level_downscale(shape, 3, default=2)
        self.assertEqual(ds, 2)
        self.assertEqual(shape, [32, 32, 32])

    def test_resolve_level_downscale_caps_small_axis(self):
        shape = [1, 64, 64]
        ds = _resolve_level_downscale(shape, 3, default=2)
        self.assertEqual(ds, (1, 2, 2))
        self.assertEqual(shape, [1, 32, 32])

    def test_resolve_level_downscale_unconstrained_axis_passthrough(self):
        shape = [None, 32, 32]
        ds = _resolve_level_downscale(shape, 3, default=2)
        self.assertEqual(ds, 2)  # all axes get default since None counts as available
        # only constrained axes are floor-divided
        self.assertEqual(shape, [None, 16, 16])

    def test_resolve_level_downscale_progressive_cap(self):
        # Simulates 4 levels for input_shape (8, 256, 256) -> last level caps Z
        shape = [8, 256, 256]
        levels = [_resolve_level_downscale(shape, 3, default=2) for _ in range(4)]
        self.assertEqual(levels[0], 2)
        self.assertEqual(levels[1], 2)
        self.assertEqual(levels[2], 2)
        # at level 3 axis 0 has size 1, can no longer downsample
        self.assertEqual(levels[3], (1, 2, 2))
        self.assertEqual(shape, [1, 16, 16])

    # ---- end-to-end build tests --------------------------------------------

    @staticmethod
    def _strided_conv_layers(model, conv_cls):
        # Conv2DTranspose subclasses Conv2D — use exact type to count encoder convs only
        unit = (1,) * (3 if conv_cls is tf.keras.layers.Conv3D else 2)
        return [
            l for l in model.layers
            if type(l) is conv_cls and getattr(l, "strides", unit) != unit
        ]

    def test_input_shape_caps_downscale_3d(self):
        # n_downsampling=4 with Z=2 should cap Z after first level
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=4,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(2, 64, 64),
        )
        strides = [l.strides for l in self._strided_conv_layers(model, tf.keras.layers.Conv3D)]
        self.assertEqual(len(strides), 4)
        # Level 0: Z=2 can downscale once -> (2,2,2). Then Z=1 -> (1,2,2) for the rest.
        self.assertEqual(strides[0], (2, 2, 2))
        for s in strides[1:]:
            self.assertEqual(s, (1, 2, 2))

    def test_input_shape_zero_axis_unconstrained_3d(self):
        # Z marked unconstrained -> all levels use isotropic downscale
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=3,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(0, 64, 64),
            normalization="batch_norm",  # unconstrained Z: WGN window not derivable, irrelevant here
        )
        strides = [l.strides for l in self._strided_conv_layers(model, tf.keras.layers.Conv3D)]
        self.assertEqual(len(strides), 3)
        for s in strides:
            self.assertEqual(s, (2, 2, 2))

    def test_input_shape_caps_downscale_2d(self):
        # Tiny H axis -> first level downsamples both, then H is capped
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=3,
            filters=16,
            filters_min=8,
            input_shape=(2, 32),
        )
        strides = [l.strides for l in self._strided_conv_layers(model, tf.keras.layers.Conv2D)]
        self.assertEqual(len(strides), 3)
        self.assertEqual(strides[0], (2, 2))  # 2,32 -> 1,16
        self.assertEqual(strides[1], (1, 2))  # 1,16 -> 1,8
        self.assertEqual(strides[2], (1, 2))  # 1,8  -> 1,4

    def test_input_shape_does_not_change_model_input(self):
        # Only downscale should be affected; the keras Input remains variable.
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=2,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(8, 64, 64),
        )
        # All spatial input dims remain None (variable)
        self.assertEqual(tuple(model.input.shape), (None, None, None, None, 1))

    def test_input_shape_with_anisotropy_forward_pass(self):
        # End-to-end: model built for input_shape (4, 32, 32) accepts that input
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=3,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(4, 32, 32),
        )
        x = np.random.rand(1, 4, 32, 32, 1).astype(np.float32)
        y = model(x, training=False).numpy()
        self.assertEqual(y.shape, (1, 4, 32, 32, 2))

    def test_input_shape_wrong_length_raises(self):
        with self.assertRaises(AssertionError):
            get_model(
                "unet",
                n_classes=2,
                n_input_channels=1,
                n_downsampling=2,
                filters=16,
                filters_min=8,
                tridimensional_mode=True,
                input_shape=(64, 64),  # only 2 entries for 3D mode
            )


# ---------------------------------------------------------------------------
# Kernel-size capping tests
# ---------------------------------------------------------------------------


@unittest.skipIf(tf is None, "tensorflow is required for U-Net tests")
class TestKernelSizeCap(unittest.TestCase):
    """``input_shape`` caps per-axis conv kernel size (odd, lower-better)."""

    # ---- pure-logic helper tests -----------------------------------------

    def test_unconstrained_returns_target(self):
        self.assertEqual(_resolve_kernel_size(5, None, 2), 5)

    def test_size_4_caps_to_3(self):
        # User-specified case: dim=4 -> max kernel is 3
        self.assertEqual(_resolve_kernel_size(5, [4, 4], 2), 3)
        self.assertEqual(_resolve_kernel_size(3, [4, 4], 2), 3)

    def test_size_8_keeps_5(self):
        self.assertEqual(_resolve_kernel_size(5, [8, 8], 2), 5)

    def test_small_axis_drops_to_1(self):
        # dim=2, ker=3: 2 < 2*(3-1)=4, drop -> 1
        self.assertEqual(_resolve_kernel_size(3, [2, 2], 2), 1)

    def test_size_1_drops_to_1(self):
        self.assertEqual(_resolve_kernel_size(5, [1, 64], 2), (1, 5))
        self.assertEqual(_resolve_kernel_size(3, [1, 64], 2), (1, 3))

    def test_even_target_forced_to_odd(self):
        # ker=4 -> 3 first; then check fit (no cap on dim 64)
        self.assertEqual(_resolve_kernel_size(4, [64, 64], 2), 3)
        # ker=4 with tiny dim collapses to 1
        self.assertEqual(_resolve_kernel_size(4, [2, 2], 2), 1)

    def test_anisotropic_returns_tuple(self):
        # Z=2 -> 1; XY=64 -> 3
        self.assertEqual(_resolve_kernel_size(3, [2, 64, 64], 3), (1, 3, 3))
        # Z=4 -> 3; XY=64 -> 5
        self.assertEqual(_resolve_kernel_size(5, [4, 64, 64], 3), (3, 5, 5))

    def test_unconstrained_axis_keeps_target(self):
        # None on axis 0, constrained on other axes
        self.assertEqual(_resolve_kernel_size(5, [None, 4, 4], 3), (5, 3, 3))

    def test_per_axis_target(self):
        # Tuple target should be honored axis-by-axis
        self.assertEqual(_resolve_kernel_size((3, 5, 5), [4, 4, 4], 3), 3)

    def test_per_axis_target_wrong_length_raises(self):
        with self.assertRaises(AssertionError):
            _resolve_kernel_size((3, 5), [4, 4, 4], 3)

    def test_progressive_reduction_7_to_5_to_3(self):
        # dim=12, ker=7: 12 >= 2*6=12 OK -> stays 7
        self.assertEqual(_resolve_kernel_size(7, [12, 12], 2), 7)
        # dim=10, ker=7: 10 < 12 -> 5; 10 >= 8 OK -> 5
        self.assertEqual(_resolve_kernel_size(7, [10, 10], 2), 5)
        # dim=6, ker=7: 6 < 12 -> 5; 6 < 8 -> 3; 6 >= 4 OK -> 3
        self.assertEqual(_resolve_kernel_size(7, [6, 6], 2), 3)

    # ---- end-to-end model build tests ------------------------------------

    @staticmethod
    def _conv_kernels(model, conv_cls):
        # Conv2DTranspose subclasses Conv2D — use exact type
        return [
            (l.name, l.kernel_size)
            for l in model.layers
            if type(l) is conv_cls
        ]

    def test_3d_input_shape_caps_kernels(self):
        # Z=4 -> ker capped to 3 on Z; XY large -> ker stays as default
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=2,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(4, 64, 64),
        )
        kernels = self._conv_kernels(model, tf.keras.layers.Conv3D)
        # All Conv3D in encoder/decoder/output should have ker[0] <= 3 on Z
        self.assertTrue(len(kernels) > 0)
        for name, ks in kernels:
            self.assertLessEqual(ks[0], 3, msg=f"{name} has ker[0]={ks[0]} on Z=4")
            # XY axes can still be 3 or 5
            self.assertIn(ks[1], (1, 3, 5), msg=f"{name} bad ker[1]={ks[1]}")

    def test_kernel_radius_never_exceeds_feature_map_size(self):
        """Compares kernels to the actual size of the input of each convolution, along each axis"""
        configs = [((y, x), "same") for y in (1, 2, 3, 6, 16, 64) for x in (1, 5, 32)]
        configs += [((z, y, x), pad) for z in (1, 2, 3, 4, 6, 8) for y, x in ((1, 16), (4, 6), (32, 2)) for pad in ("same", "valid")]
        for shape, z_padding in configs:
            with self.subTest(shape=shape, z_padding=z_padding):
                tridim = len(shape) == 3
                model = get_model("unet", n_classes=3, tridimensional_mode=tridim, input_shape=shape, n_downsampling=3,
                                  filters=16, filters_min=8, normalization="no_norm", z_padding=z_padding)
                margin = resolve_z_margin(None, 3, shape[0]) if z_padding == "valid" else 0
                convs = [l for l in model.layers if type(l).__name__ in ("Conv2D", "Conv3D")]
                x = np.zeros((1,) + ((shape[0] + 2 * margin,) + shape[1:] if tridim else shape) + (1,), "float32")
                probe = tf.keras.Model(model.input, [l.input for l in convs])
                values = [tuple(v.shape[1:-1]) for v in probe(x)]
                self.assertEqual(model(x).shape[1:-1], shape)
                for l, size in zip(convs, values):
                    for k, s in zip(l.kernel_size, size):
                        self.assertLessEqual(k // 2, s - 1, f"{l.name}: kernel {l.kernel_size}, size: {size}")

    def test_level_without_downsampling(self):
        """Shapes that cannot be divided by two at each level: remaining levels keep the same size"""
        for shape, down in (((100, 100), 4), ((60, 25), 4), ((1, 30, 30), 4)):
            for maxpool in (False, True):
                for normalization in ("no_norm", "wgn"):
                    with self.subTest(shape=shape, maxpool=maxpool, normalization=normalization):
                        model = get_model("unet", n_classes=3, tridimensional_mode=len(shape) == 3, input_shape=shape, n_downsampling=down,
                                          filters=16, filters_min=8, normalization=normalization, maxpool=maxpool)
                        out = model(np.random.default_rng(0).random((1,) + shape + (1,), "float32"))
                        self.assertEqual(tuple(out.shape), (1,) + shape + (3,))
                        with tf.GradientTape() as tape: # all layers are connected
                            loss = tf.reduce_mean(model(np.random.default_rng(0).random((1,) + shape + (1,), "float32"))[..., 0])
                        self.assertTrue(all(g is not None for g in tape.gradient(loss, model.trainable_variables)))

    def test_3d_tiny_z_forces_kernel_1(self):
        # Z=2 forces kernel along Z to 1 everywhere
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=2,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(2, 64, 64),
        )
        kernels = self._conv_kernels(model, tf.keras.layers.Conv3D)
        for name, ks in kernels:
            self.assertEqual(ks[0], 1, msg=f"{name} ker[0]={ks[0]} on Z=2 must be 1")

    def test_kernels_are_odd_in_2d(self):
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=3,
            filters=16,
            filters_min=8,
            input_shape=(8, 64),
        )
        kernels = self._conv_kernels(model, tf.keras.layers.Conv2D)
        for name, ks in kernels:
            for k in ks:
                self.assertEqual(k % 2, 1, msg=f"{name} kernel must be odd, got {ks}")

    def test_unconstrained_input_keeps_default_kernels(self):
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=2,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            normalization="batch_norm",  # unconstrained input: avoid WGN's feature-size-derived window
        )
        kernels = self._conv_kernels(model, tf.keras.layers.Conv3D)
        seen = {ks for _, ks in kernels}
        # No tuples should appear when input_shape is unconstrained
        for ks in seen:
            self.assertEqual(ks[0], ks[1])
            self.assertEqual(ks[1], ks[2])
        # The encoder still uses 3 and 5 plus the output_conv at 3
        scalar_kernels = {ks[0] for ks in seen}
        self.assertTrue(scalar_kernels.issubset({3, 5}))

    def test_forward_pass_with_kernel_capping(self):
        # End-to-end with anisotropic Z and capped kernels
        model = get_model(
            "unet",
            n_classes=2,
            n_input_channels=1,
            n_downsampling=3,
            filters=16,
            filters_min=8,
            tridimensional_mode=True,
            input_shape=(4, 32, 32),
        )
        x = np.random.rand(1, 4, 32, 32, 1).astype(np.float32)
        y = model(x, training=False).numpy()
        self.assertEqual(y.shape, (1, 4, 32, 32, 2))

    def test_output_kernel_size_propagated_to_get_unet(self):
        # Direct call: output_kernel_size kwarg controls the final conv
        model = get_unet(
            n_classes=2,
            encoder_settings=[[{"filters": 8}, {"filters": 8, "downscale": 2, "maxpool": False}]],
            feature_settings=[{"filters": 8}],
            decoder_settings=[{"filters": 8}],
            output_kernel_size=(1, 3),
        )
        out = next(l for l in model.layers if l.name == "output_conv")
        self.assertEqual(out.kernel_size, (1, 3))


# ---------------------------------------------------------------------------
# Iterator tests
#
# We exercise ``get_iterator`` with a minimal in-memory ``DatasetIO`` so the
# test does not depend on an .h5 file. The goal is to verify that
# ``tridimensional_mode`` is forwarded to :class:`MultiChannelIterator` as
# ``n_spatial_dims=3``.
# ---------------------------------------------------------------------------

try:
    from dataset_iterator.datasetIO.datasetIO import DatasetIO
    from pix_mclass.training import get_iterator
    _ITERATOR_DEPS_OK = True
except Exception:  # pragma: no cover - exercised only if deps are missing
    DatasetIO = object  # type: ignore[assignment,misc]
    _ITERATOR_DEPS_OK = False


class _InMemoryDataset:
    """Minimal stand-in for an h5py dataset (supports ``shape`` and slicing)."""

    def __init__(self, array):
        self._array = np.asarray(array)

    @property
    def shape(self):
        return self._array.shape

    def __len__(self):
        return self._array.shape[0]

    def __getitem__(self, item):
        return np.copy(self._array[item])


class _InMemoryDatasetIO(DatasetIO):  # type: ignore[misc]
    """Minimal :class:`DatasetIO` returning numpy arrays directly from a dict."""

    def __init__(self, datasets):
        super().__init__()
        self._datasets = {k: _InMemoryDataset(v) for k, v in datasets.items()}

    def close(self):
        return None

    def get_dataset_paths(self, channel_keyword, group_keyword):
        return [
            p for p in self._datasets
            if (channel_keyword is None or p.endswith(channel_keyword))
            and (group_keyword is None or group_keyword in p)
        ]

    def get_dataset(self, path):
        return self._datasets[path]

    def get_attribute(self, path, attribute_name):
        return None

    def __contains__(self, key):
        return key in self._datasets

    def get_parent_path(self, path):
        return path.rsplit("/", 1)[0] if "/" in path else ""


@unittest.skipIf(not _ITERATOR_DEPS_OK, "dataset_iterator / pix_mclass.training import failed")
class TestGetIterator(unittest.TestCase):
    """Verify ``tridimensional_mode`` is forwarded to the iterator."""

    @staticmethod
    def _make_2d_io(n=4, h=16, w=16, n_classes=3):
        rng = np.random.default_rng(0)
        raw = rng.random(size=(n, h, w), dtype=np.float32)
        classes = rng.integers(0, n_classes + 1, size=(n, h, w)).astype(np.float32)
        return _InMemoryDatasetIO({"/group/raw": raw, "/group/classes": classes})

    @staticmethod
    def _make_3d_io(n=2, d=8, h=16, w=16, n_classes=3):
        rng = np.random.default_rng(1)
        raw = rng.random(size=(n, d, h, w), dtype=np.float32)
        classes = rng.integers(0, n_classes + 1, size=(n, d, h, w)).astype(np.float32)
        return _InMemoryDatasetIO({"/group/raw": raw, "/group/classes": classes})

    def test_default_is_2d(self):
        it = get_iterator(self._make_2d_io(), scaling_data_generator=None, batch_size=2)
        self.assertEqual(it.n_spatial_dims, 2)

    def test_tridimensional_mode_sets_n_spatial_dims_to_3(self):
        it = get_iterator(
            self._make_3d_io(),
            scaling_data_generator=None,
            batch_size=1,
            tridimensional_mode=True,
        )
        self.assertEqual(it.n_spatial_dims, 3)

    def test_2d_iterator_yields_batches(self):
        it = get_iterator(self._make_2d_io(), scaling_data_generator=None, batch_size=2)
        x, y = it[0]
        # x: (B, H, W, C_in); y: (B, H, W, 2)  -- output channel is concatenated with mask
        self.assertEqual(x.ndim, 4)
        self.assertEqual(y.ndim, 4)
        self.assertEqual(x.shape[0], 2)

    def test_3d_iterator_yields_batches(self):
        it = get_iterator(
            self._make_3d_io(),
            scaling_data_generator=None,
            batch_size=1,
            tridimensional_mode=True,
        )
        x, y = it[0]
        self.assertEqual(x.ndim, 5, "3D batch must have rank 5: (B, D, H, W, C)")
        self.assertEqual(y.ndim, 5)
        self.assertEqual(x.shape[0], 1)


@unittest.skipIf(tf is None, "tensorflow is required for loss tests")
class TestTemperedFocalCrossEntropySparse(unittest.TestCase):
    """Cover the sparse-label path of :class:`TemperedFocalCrossEntropy`.

    Regression guard for a bug where ``num_classes`` was read from ``y_true``
    instead of ``y_pred``. In sparse mode ``y_true``'s last axis holds class
    *indices* (size 1), so the one-hot was built with ``depth=1`` and then
    broadcast over the class axis. The loss became ``sum_k -log(p_k)``, whose
    minimum is the *uniform* distribution: training collapsed to a flat softmax
    and only class 0 carried any gradient.

    The parameter grid below spans every branch of ``call`` / ``_tempered_log``
    (label smoothing, focal weighting, tempered log, pseudo-Huber floor), since
    ``num_classes`` feeds both the one-hot depth and the smoothing target.
    """

    N_CLASSES = 3

    # (label_smoothing, focal_weight, temperature, pseudo_huber)
    PARAM_GRID = (
        (0.0, 0.0, 0.0, 0.0),    # plain cross-entropy
        (0.01, 0.0, 0.0, 0.0),   # label smoothing only
        (0.0, 2.0, 0.0, 0.0),    # focal only
        (0.0, 0.0, 0.5, 0.0),    # tempered log only
        (0.0, 0.0, 0.0, 0.3),    # pseudo-Huber floor only
        (0.1, 2.0, 0.2, 0.2),    # everything at once
    )

    def _loss(self, sparse, **kwargs):
        return TemperedFocalCrossEntropy(sparse=sparse, **kwargs)

    def _params(self, ls, fw, t, ph):
        return dict(label_smoothing=ls, focal_weight=fw, temperature=t, pseudo_huber=ph)

    @staticmethod
    def _sparse_labels(classes):
        """(N,) class indices -> sparse label tensor of shape (N, 1, 1)."""
        return tf.constant(np.asarray(classes, dtype="float32").reshape(-1, 1, 1))

    @classmethod
    def _one_hot_labels(cls, classes):
        """(N,) class indices -> dense one-hot tensor of shape (N, 1, n_classes)."""
        idx = np.asarray(classes, dtype="int32")
        dense = np.eye(cls.N_CLASSES, dtype="float32")[idx]
        return tf.constant(dense.reshape(-1, 1, cls.N_CLASSES))

    @classmethod
    def _preds(cls, rows):
        return tf.constant(np.asarray(rows, dtype="float32").reshape(-1, 1, cls.N_CLASSES))

    def test_sparse_matches_dense_one_hot(self):
        """Sparse indices and the equivalent one-hot labels must give equal loss.

        This is the direct regression test: pre-fix the sparse branch built a
        depth-1 one-hot, so the two paths disagreed.
        """
        classes = [0, 1, 2, 1]
        y_sparse = self._sparse_labels(classes)
        y_dense = self._one_hot_labels(classes)
        y_pred = self._preds([
            [0.70, 0.20, 0.10],
            [0.15, 0.80, 0.05],
            [0.25, 0.15, 0.60],
            [0.40, 0.35, 0.25],
        ])
        for ls, fw, t, ph in self.PARAM_GRID:
            with self.subTest(label_smoothing=ls, focal_weight=fw, temperature=t, pseudo_huber=ph):
                params = self._params(ls, fw, t, ph)
                sparse_loss = self._loss(True, **params).call(y_sparse, y_pred).numpy()
                dense_loss = self._loss(False, **params).call(y_dense, y_pred).numpy()
                np.testing.assert_allclose(sparse_loss, dense_loss, rtol=1e-5, atol=1e-6)

    def test_loss_is_symmetric_across_classes(self):
        """The same prediction quality must cost the same whatever the true class.

        Pre-fix only class 0 contributed (classes 1/2 were left with the
        label-smoothing residue, ~100x smaller).
        """
        y_true = self._sparse_labels([0, 1, 2])
        y_pred = self._preds([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])
        for ls, fw, t, ph in self.PARAM_GRID:
            with self.subTest(label_smoothing=ls, focal_weight=fw, temperature=t, pseudo_huber=ph):
                loss = self._loss(True, **self._params(ls, fw, t, ph)).call(y_true, y_pred).numpy().ravel()
                np.testing.assert_allclose(loss, loss[0], rtol=1e-5, atol=1e-6)

    def test_correct_prediction_beats_uniform(self):
        """A confident correct prediction must cost less than a uniform softmax.

        Pre-fix this was inverted (4.83 correct vs 3.30 uniform), making the
        flat output the loss minimum -- the "collapse to uniform" symptom.
        """
        classes = [0, 1, 2]
        y_true = self._sparse_labels(classes)
        correct = self._preds([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])
        uniform = self._preds([[1.0 / self.N_CLASSES] * self.N_CLASSES] * len(classes))
        for ls, fw, t, ph in self.PARAM_GRID:
            with self.subTest(label_smoothing=ls, focal_weight=fw, temperature=t, pseudo_huber=ph):
                loss = self._loss(True, **self._params(ls, fw, t, ph))
                correct_loss = loss.call(y_true, correct).numpy()
                uniform_loss = loss.call(y_true, uniform).numpy()
                self.assertTrue(
                    np.all(correct_loss < uniform_loss),
                    f"correct prediction must cost less than uniform: "
                    f"{correct_loss.ravel()} vs {uniform_loss.ravel()}",
                )

    def test_loss_decreases_with_confidence_in_true_class(self):
        """Loss must be monotonically decreasing in the true-class probability.

        Only below the confidence ceiling set by label smoothing: with smoothing
        strength eps the optimum sits at ``p_true ~ 1 - eps`` and the loss turns
        back up beyond it, which is precisely what smoothing is for. So the sweep
        stops short of ``1 - eps``.
        """
        y_true = self._sparse_labels([0])
        for ls, fw, t, ph in self.PARAM_GRID:
            with self.subTest(label_smoothing=ls, focal_weight=fw, temperature=t, pseudo_huber=ph):
                loss = self._loss(True, **self._params(ls, fw, t, ph))
                ceiling = 1.0 - ls
                values = [
                    float(loss.call(y_true, self._preds([[p, (1.0 - p) / 2.0, (1.0 - p) / 2.0]])).numpy().ravel()[0])
                    for p in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95) if p < ceiling
                ]
                self.assertGreater(len(values), 2, "sweep must retain enough points to be meaningful")
                self.assertTrue(
                    np.all(np.diff(values) < 0),
                    f"loss must decrease as p_true grows (below the {ceiling:.2f} "
                    f"smoothing ceiling), got {values}",
                )

    def test_sparse_output_shape_drops_class_axis(self):
        """Loss must be per-pixel (class axis reduced) to match sample_weight rank."""
        y_true = tf.constant(np.zeros((2, 4, 5, 1), dtype="float32"))
        y_pred = tf.constant(np.full((2, 4, 5, self.N_CLASSES), 1.0 / self.N_CLASSES, dtype="float32"))
        loss = self._loss(True, **self._params(0.01, 2.0, 0.0, 0.0))
        self.assertEqual(loss.call(y_true, y_pred).shape, (2, 4, 5))

    def test_weighted_sparse_loss_wrapper_is_class_symmetric(self):
        """The wrapper used by the training script must also be class-symmetric.

        ``get_weighted_sparse_categorical_tempered_focal_loss`` is what
        ``training_pixmclass.py`` actually builds; it splits ``y_true`` into
        (labels, annotation mask) and applies per-class weights.
        """
        weights = np.ones((self.N_CLASSES,), dtype="float32")
        loss_func = get_weighted_sparse_categorical_tempered_focal_loss(
            weights, dtype="float32", label_smoothing=0.01, focal_weight=0.0,
            temperature=0.0, pseudo_huber=0.0,
        )
        labels = np.array([0, 1, 2], dtype="float32").reshape(-1, 1, 1)
        mask = np.ones_like(labels)                      # all pixels annotated
        y_true = tf.constant(np.concatenate([labels, mask], axis=-1))
        y_pred = self._preds([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])
        per_class = [float(loss_func(y_true[i:i + 1], y_pred[i:i + 1]).numpy()) for i in range(self.N_CLASSES)]
        np.testing.assert_allclose(per_class, per_class[0], rtol=1e-5, atol=1e-6)


class TestSeparablePooling(unittest.TestCase):
    def test_same_as_2d_pooling(self):
        from pix_mclass.window_group_norm import _avg_pool2d_separable
        x = tf.constant(np.random.default_rng(0).normal(size=(2, 13, 16, 3)), dtype="float32")
        for window in [(1, 1), (5, 1), (4, 7), (13, 16), (32, 32)]:
            expected = tf.nn.avg_pool2d(x, ksize=window, strides=1, padding="SAME")
            np.testing.assert_allclose(_avg_pool2d_separable(x, window), expected, atol=1e-5, err_msg=str(window))


class TestValidZ(unittest.TestCase):
    """z_padding = "valid": no padding along the Z-axis"""

    @staticmethod
    def _model(z_margin=None, n_downsampling=2, tile=(5, 16, 16), **kwargs):
        params = dict(n_classes=3, filters=16, filters_min=4, n_downsampling=n_downsampling,
                      tridimensional_mode=True, input_shape=tile, z_padding="valid", z_margin=z_margin)
        params.update(kwargs)
        return get_model("unet", **params)

    def test_z_contractions(self):
        for z, n, expected in [(1, 4, [1, 1, 1, 1]), (2, 4, [2, 1, 1, 1]), (4, 4, [2, 2, 1, 1]), (6, 4, [3, 2, 1, 1]), (9, 3, [3, 3, 1]),
                               (12, 3, [3, 2, 2]), (16, 4, [2, 2, 2, 2]), (5, 3, [1, 1, 1]), (10, 3, [2, 1, 1]), (16, 2, [2, 2]), (None, 2, [1, 1]), (0, 2, [1, 1])]:
            self.assertEqual(get_z_contractions(z, n), expected)

    def test_single_plane_at_feature_level(self):
        for z, n_down in ((1, 2), (2, 3), (4, 4), (6, 3), (9, 2), (12, 3), (16, 4)):
            for margin in (1, 2, 3, 5):
                for maxpool in (False, True):
                    with self.subTest(z=z, n_down=n_down, margin=margin, maxpool=maxpool):
                        model = self._model(margin, n_down, tile=(z, 16, 16), maxpool=maxpool, normalization="no_norm")
                        probe = tf.keras.Model(model.input, [model.get_layer("features_op1").output, model.output])
                        features, out = probe(np.zeros((1, z + 2 * margin, 16, 16, 1), "float32"))
                        self.assertEqual(features.shape[1], 1)
                        self.assertEqual(tuple(out.shape), (1, z, 16, 16, 3))

    def test_all_margins(self):
        """any margin can be reached"""
        for z, n_down in ((1, 1), (4, 2), (9, 2), (18, 3), (81, 4), (16, 5)):
            costs = _z_costs(get_z_contractions(z, n_down))
            n_ops = [_n_encoder_ops(l, n_down) for l in range(n_down + 1)]
            max_margin = sum(n * c for n, c in zip(n_ops, costs))
            for m in list(range(1, min(max_margin, 20) + 1)) + [max_margin - 1, max_margin]:
                n_convs = _distribute_z_margin(resolve_z_margin(m, n_down, z), costs, n_ops)
                self.assertEqual(sum(n * c for n, c in zip(n_convs, costs)), m)
            with self.assertRaises(ValueError):
                resolve_z_margin(max_margin + 1, n_down, z)

    def test_output_shape(self):
        for n_down, margin, kw in [(1, 1, {}), (2, None, {}), (2, 6, {}), (3, None, {"maxpool": True}), (3, 9, {}),
                                   (2, 2, {"skip_omit": [0]}), (2, 5, {"maxpool": True, "n_inputs": 2})]:
            for tile_z in (1, 4, 5, 6):
                with self.subTest(n_down=n_down, margin=margin, tile_z=tile_z, **kw):
                    contraction = _z_costs(get_z_contractions(tile_z, n_down))[-1]
                    m = 2 if margin is None else margin
                    model = self._model(margin, n_down, tile=(tile_z, 16, 16), **kw)
                    for z in (contraction, 3 * contraction): # any multiple of contraction
                        x = np.zeros((1, z + 2 * m, 16, 16, 1), "float32")
                        out = model([x] * kw["n_inputs"] if "n_inputs" in kw else x)
                        self.assertEqual(tuple(out.shape), (1, z, 16, 16, 3))

    def test_plane_depends_only_on_margin(self):
        """prediction of a block of planes does not depend on the number of planes, but depends on planes up to z_margin"""
        rng = np.random.default_rng(0)
        for norm, tile_z, margin, maxpool in (("wgn", 1, 3, False), ("batch_norm", 1, 3, False), ("wgn", 4, 3, False), ("wgn", 4, 5, True), ("no_norm", 4, 7, False),
                                              ("wgn", 6, 4, False), ("no_norm", 6, 2, True), ("wgn", 3, 2, False), ("wgn", 3, 5, False)):
            with self.subTest(norm=norm, tile_z=tile_z, margin=margin, maxpool=maxpool):
                model = self._model(margin, normalization=norm, tile=(tile_z, 16, 16), maxpool=maxpool)
                n_blocks = 3
                x = rng.normal(size=(1, n_blocks * tile_z + 2 * margin, 16, 16, 1)).astype("float32")
                full = model(x, training=False).numpy()
                self.assertEqual(full.shape[1], n_blocks * tile_z)
                for b in range(n_blocks):
                    z = b * tile_z
                    np.testing.assert_allclose(model(x[:, z:z + tile_z + 2 * margin], training=False).numpy()[0], full[0, z:z + tile_z], atol=1e-5)
                for plane, block, sl in ((0, 0, slice(1, None)), (-1, -1, slice(0, -1))): # first / last planes: only used by first / last block
                    x2 = x.copy()
                    x2[:, plane] += 5
                    diff = np.abs(model(x2, training=False).numpy() - full).max(axis=(0, 2, 3, 4)).reshape(n_blocks, tile_z).max(axis=1)
                    self.assertGreater(diff[block], 1e-7)
                    self.assertLess(diff[sl].max(), 1e-5)

    def test_residuals_are_aligned(self):
        """planes of the residuals after crop correspond to the planes of the decoder"""
        for tile_z, margin, maxpool in ((4, 3, False), (4, 7, True), (6, 5, False), (9, 8, False), (1, 4, False)):
            with self.subTest(tile_z=tile_z, margin=margin, maxpool=maxpool):
                model = self._model(margin, tile=(tile_z, 16, 16), maxpool=maxpool, normalization="no_norm")
                z = 2 * tile_z
                concat = [l for l in model.layers if l.name.endswith("_resConcat")]
                self.assertEqual(len(concat), 2)
                res = tf.keras.Model(model.input, [l.input[0] for l in concat] + [l.input[1] for l in concat])
                size = z + 2 * margin
                x = tf.Variable(np.random.default_rng(0).normal(size=(1, size, 16, 16, 1)).astype("float32"))
                shapes = [o.shape for o in res(x)]
                for i in range(2):
                    self.assertEqual(shapes[i][1], shapes[i + 2][1])
                    with tf.GradientTape() as tape:
                        r = res(x)[i]
                        n = r.shape[1]
                        loss = tf.reduce_sum(r[:, 0]) # first plane
                    g = np.abs(tape.gradient(loss, x).numpy()).max(axis=(0, 2, 3, 4))
                    used = np.flatnonzero(g > 0)
                    # planes used by the first plane are centered on the corresponding block of planes
                    self.assertAlmostEqual((used[0] + used[-1]) / 2, margin + (z / n - 1) / 2)

    def test_yx_same_padding(self):
        """convolutions with valid padding along Z are equivalent to same padding far from Z borders"""
        for maxpool in (False, True):
            with self.subTest(maxpool=maxpool):
                valid = self._model(6, normalization="no_norm", maxpool=maxpool, tile=(1, 16, 16))
                self.assertFalse(any(l.padding == "same" and l.kernel_size[0] > 1 for l in valid.layers if isinstance(l, tf.keras.layers.Conv3D)))
                x = np.random.default_rng(0).normal(size=(1, 13, 16, 16, 1)).astype("float32")
                out = valid(x).numpy()
                # same convolutions with padding = same
                for l in valid.layers:
                    if l.name.endswith("_pad") or not isinstance(l, tf.keras.layers.Conv3D) or l.padding != "valid":
                        continue
                    pad = valid.get_layer(l.name + "_pad")
                    y = np.random.default_rng(1).normal(size=(1, 5, 8, 8, l.kernel.shape[-2])).astype("float32")
                    same = tf.nn.conv3d(y, l.kernel, (1,) + tuple(l.strides) + (1,), "SAME") + l.bias
                    act = l.activation(same)
                    np.testing.assert_allclose(l(pad(y)), act[:, 1:-1], atol=1e-5)
                self.assertEqual(out.shape, (1, 1, 16, 16, 3))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            self._model(7, 2, tile=(1, 16, 16))
        with self.assertRaises(ValueError):
            self._model(0, 2)
        with self.assertRaises(ValueError):
            get_model("unet", n_classes=3, z_padding="valid")

    def test_odd_z_same_padding(self):
        """number of planes that cannot be divided by 2: no crash at skip connections"""
        for z in (5, 6, 7):
            model = get_model("unet", n_classes=3, filters=16, filters_min=4, n_downsampling=2, tridimensional_mode=True, input_shape=(z, 16, 16))
            self.assertEqual(tuple(model(np.zeros((1, z, 16, 16, 1), "float32")).shape), (1, z, 16, 16, 3))

    @unittest.skipIf(DatasetIO is object, "dataset_iterator is required")
    def test_iterator(self):
        from dataset_iterator.datasetIO.dictDatasetIO import DictDatasetIO
        rng = np.random.default_rng(0)
        shape, margin = (3, 6, 32, 32), 2
        labels = rng.integers(0, 4, size=shape)  # 0 = not annotated
        ds = DictDatasetIO({"/raw": labels.astype("float32"), "/classes": labels.astype("int32")})
        for tiling in (None, dict(tile_shape=(4, 16, 16), n_tiles=3, zoom_probability=0, perform_augmentation=True)):
            with self.subTest(tiling=tiling):
                it = get_iterator(ds, None, input_channel_keywords="/raw", class_keyword="/classes", batch_size=3,
                                  tiling_parameters=tiling, tridimensional_mode=True, z_margin=margin, shuffle=False)
                for i in range(len(it)):
                    x, y = it[i]
                    self.assertEqual(x.shape[1], y.shape[1] + 2 * margin)
                    if tiling is not None:
                        self.assertEqual(y.shape[1:4], (4, 16, 16))
                    # image contains the labels: must be aligned with outputs
                    center = x[:, margin:-margin, ..., 0]
                    annotated = y[..., 1] > 0
                    np.testing.assert_array_equal(y[..., 0][annotated], center[annotated] - 1)
                    # planes added on borders of the image are copies of the first / last plane and not annotated
                    if tiling is None:
                        np.testing.assert_array_equal(annotated, center > 0)
                        for p in range(margin):
                            np.testing.assert_array_equal(x[:, p], x[:, margin])
                            np.testing.assert_array_equal(x[:, -1 - p], x[:, -1 - margin])


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
