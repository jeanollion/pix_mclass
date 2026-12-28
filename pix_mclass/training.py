import numpy as np
from dataset_iterator import MultiChannelIterator
from dataset_iterator import extract_tile_random_zoom_function
from dataset_iterator.image_data_generator import data_generator_to_channel_postprocessing_fun
from .utils import ensure_multiplicity

def get_z_margin_function(z_margin:int, tile_function=None):
    """Tiling function for networks that lose z_margin planes on each side along Z.

    Images are extended by z_margin planes on each side before tiling, so that all planes can be predicted: first and
    last planes of images are repeated (as done at prediction) and masks are filled with zeros (= not annotated).
    tile_function: tiling function whose tile_shape includes margins. None: no tiling
    """
    def pad(batch, is_mask):
        width = [(0, 0), (z_margin, z_margin)] + [(0, 0)] * (batch.ndim - 2)
        return np.pad(batch, width) if is_mask else np.pad(batch, width, mode="edge")
    def func(batch, is_mask, allow_random:bool=True, **kwargs):
        if isinstance(batch, (list, tuple)):
            batch = [pad(b, m) for b, m in zip(batch, ensure_multiplicity(len(batch), is_mask))]
        else:
            batch = pad(batch, is_mask)
        return batch if tile_function is None else tile_function(batch, is_mask, allow_random=allow_random, **kwargs)
    if tile_function is not None: # attributes used by iterators
        func.__dict__.update(tile_function.__dict__)
    return func

def get_iterator(
    dataset, scaling_data_generator, illumination_data_generator=None,
    input_channel_keywords="raw", class_keyword:str="classes", train_group_keyword:str=None,
    batch_size:int=16, step_number:int=0,
    tiling_parameters:dict = None,
    elasticdeform_parameters=None,
    tridimensional_mode:bool=False,
    z_margin:int=0,
    dtype="float32", shuffle:bool=True, memory_persistent:bool=False):

    """Training Iterator.

    Parameters
    ----------
    dataset : either string or DatasetIO object
        if a string: path to .h5 file containing
    train_group_keyword : str or list of stf
        keyword contained in the path of the training dataset, in order to exclude the evaluation dataset
    scaling_data_generator : ImageDataGenerator or list of ImageDataGenerator (one per channel)
        applied to each channel before elastic deform and tiling, only on channel image and not on classes.
        should only modify intensity and not deform the image as they will not be applied on class image
    illumination_data_generator : ImageDataGenerator or list of ImageDataGenerator (one per channel)
        applied to each channel after elastic deform and tiling, only on channel image and not on classes.
        should only modify intensity and not deform the image as they will not be applied on class image
    step_number : int
    z_margin : int
        only in 3D: number of planes lost on each side by the network (valid padding along Z).
        Input tiles have 2 * z_margin more planes than tile_shape (see get_z_margin_function), whereas output tiles have the shape tile_shape

    Returns
    -------
    iterator of tiled images

    """

    if z_margin > 0:
        assert tridimensional_mode, "z_margin is only available in 3D"
        if tiling_parameters is not None:
            tile_shape = ensure_multiplicity(3, tiling_parameters["tile_shape"])
            tiling_parameters = dict(tiling_parameters, tile_shape=[tile_shape[0] + 2 * z_margin] + list(tile_shape[1:]))
    extract_tiles_fun = None if tiling_parameters is None else extract_tile_random_zoom_function(**tiling_parameters)

    if z_margin > 0:
        extract_tiles_fun = get_z_margin_function(z_margin, extract_tiles_fun)
    crop = (lambda batch: batch[:, z_margin:-z_margin]) if z_margin > 0 else (lambda batch: batch)

    if isinstance(input_channel_keywords, (list, tuple)):
        channel_keywords = list(input_channel_keywords)
        channel_keywords.append(class_keyword)
        n_inputs = len(input_channel_keywords)
    else:
        channel_keywords = [input_channel_keywords, class_keyword]
        n_inputs = 1
    input_channels = list(range(n_inputs))
    scaling_data_generator = ensure_multiplicity(n_inputs, scaling_data_generator)
    if isinstance(scaling_data_generator, tuple):
        scaling_data_generator = [scaling_data_generator]
    scaling_data_generator.append(None) # classes
    if illumination_data_generator is not None:
        pp_fun = data_generator_to_channel_postprocessing_fun(illumination_data_generator, input_channels)
    else:
        pp_fun = None
    zero = np.zeros(shape=1, dtype=dtype)[0]
    one = np.ones(shape=1, dtype=dtype)[0]
    iterator_params = dict(dataset=dataset,
                           channel_keywords=channel_keywords,
                           input_channels = input_channels,
                           output_channels = [n_inputs],
                           mask_channels=[n_inputs],
                           group_keyword = train_group_keyword,
                           weight_map_functions = [lambda batch: np.where(crop(batch)==0, zero, one)],  # to avoid unlabeled data be mixed with label 0
                           output_postprocessing_functions = [lambda batch : np.where(crop(batch)>0, crop(batch)-one, zero)],  # labels must be in range [0, nlabels-1]
                           extract_tile_function = extract_tiles_fun,
                           image_data_generators = scaling_data_generator,
                           perform_data_augmentation=True,
                           elasticdeform_parameters=elasticdeform_parameters,
                           channels_postprocessing_function=pp_fun,
                           n_spatial_dims=3 if tridimensional_mode else 2,
                           batch_size=batch_size,
                           incomplete_last_batch_mode="CONSTANT_SIZE",
                           shuffle=shuffle, step_number=step_number,
                           dtype=dtype, memory_persistent=memory_persistent)

    train_it = MultiChannelIterator(**iterator_params)
    return train_it
