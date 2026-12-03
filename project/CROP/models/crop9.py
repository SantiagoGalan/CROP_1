"""Crop8 con intensidad uniforme en las imágenes que recibe el predictor."""

import tensorflow as tf

from project.CROP.models.crop8 import Crop8


class Crop9(Crop8):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_params["predictor_pixel_value"] = 0.5
        self.default_params["predictor_pixel_threshold"] = 0.01

    def _predictor_input(self, images):
        images = tf.convert_to_tensor(images, dtype_hint=tf.float32)
        threshold = tf.cast(self.model_params["predictor_pixel_threshold"], images.dtype)
        pixel_value = tf.cast(self.model_params["predictor_pixel_value"], images.dtype)
        return tf.where(images > threshold, pixel_value, tf.zeros_like(images))
