"""CROP con correcciones gamma y delta y proyección por distancia al CVAE."""

import numpy as np
import tensorflow as tf

from project.CROP.models.crop_base_model import CropBaseModel
from project.custom_layers.sampling import Sampling


class Crop9(CropBaseModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_params["gamma"] = 1.5
        self.default_params["delta"] = 0.353

    def mix(self, source1_gt, source2_gt, mix_params):
        if mix_params["alpha_mix"] != 0.5:
            raise ValueError(f"{type(self).__name__} requiere alpha_mix = 0.5")
        sources = (source1_gt, source2_gt)
        self._debug_originals = None
        if all(source[:1].size == 28 * 28 for source in sources):
            self._debug_originals = tuple(
                source[:1].astype(np.float32).reshape(1, -1) for source in sources
            )
        self._debug_pixel = (14, 14)
        return super().mix(source1_gt, source2_gt, mix_params)

    def _debug_pixel_value(self, images):
        return float(np.asarray(images[0]).reshape(28, 28)[self._debug_pixel])

    def filter(self, other, mixed_input, alpha, bias, slope, *, debug_stages=None):
        #residual = tf.clip_by_value(2 * mixed_input - other, 0, 1)
        residual = 2 * mixed_input - other
        condition = self.predictor(self._predictor_input(residual), training=False)
        encoded = self.cvae.encoder([residual, condition], training=False)
        z = Sampling()((encoded[0], encoded[1] + alpha))
        decoded = self.cvae.decoder([z, condition], training=False)
        mask = tf.sigmoid((decoded - bias) * slope)
        masked_mix = mixed_input * mask
        single_mask_pixels = mixed_input > 0.5
        estimate = tf.where(single_mask_pixels, masked_mix, 2 * masked_mix)
        self._record_filter_debug(debug_stages, other, residual, decoded, mask, estimate)

        mix_error = (estimate + other) / 2 - mixed_input
        gamma = self.model_params["gamma"]
        after_gamma = tf.where(single_mask_pixels, estimate - gamma * mix_error, estimate)

        delta = self.model_params["delta"]
        estimate = tf.where(single_mask_pixels, after_gamma + delta * (decoded - after_gamma), after_gamma)
        self._record_debug_stages(
            debug_stages,
            ("Estimación después de gamma", after_gamma),
            ("Estimación después de delta", estimate),
        )

        return estimate, mask, condition, decoded

    def decode(self):
        p = self.model_params
        mixed = tf.convert_to_tensor(self.mixed_input)
        debug1, debug2 = self._new_debug_stages()
        initial1, initial2 = self.source1_estimation, self.source2_estimation

        self.source1_estimation, self.mask1, self.predictions1, decoded1 = self.filter(
            self.source2_estimation, mixed, p["alpha_2"], p["bias"], p["slope"], debug_stages=debug1
        )
        self.source2_estimation, self.mask2, self.predictions2, decoded2 = self.filter(
            self.source1_estimation, mixed, p["alpha_1"], p["bias"], p["slope"], debug_stages=debug2
        )
        self.enforce_mixture(decoded1, decoded2)
        self._record_debug_stages(debug1, ("Estimación después de la proyección", self.source1_estimation))
        self._record_debug_stages(debug2, ("Estimación después de la proyección", self.source2_estimation))
        self._show_debug_stages(debug1, debug2, pixel=self._debug_pixel)
        if debug1 is not None:
            self._show_debug_trajectory(debug1, debug2, initial1, initial2, decoded1, decoded2)

    def _show_debug_trajectory(self, debug1, debug2, initial1, initial2, decoded1, decoded2):
        # Las últimas cuatro imágenes de cada filtro son las estimaciones sucesivas.
        (_, masked1), (_, gamma1), (_, delta1), (_, projected1) = debug1[-4:]
        (_, masked2), (_, gamma2), (_, delta2), (_, projected2) = debug2[-4:]
        stages = [
            ("Inicio", initial1, initial2),
            ("Máscara · filtro 1", masked1, initial2),
            ("Gamma · filtro 1", gamma1, initial2),
            ("Delta · filtro 1", delta1, initial2),
            ("Máscara · filtro 2", delta1, masked2),
            ("Gamma · filtro 2", delta1, gamma2),
            ("Delta · filtro 2", delta1, delta2),
            ("Proyección", projected1, projected2),
        ]
        mixed = self._debug_pixel_value(self.mixed_input)
        projected = (projected1, projected2)
        # Fija el orden de los ejes usando las reconstrucciones tras la proyección.
        first_estimates = tuple(tf.reshape(image[:1], (1, -1)) for image in projected)
        direct, swapped = self.metrics_cal.psnr_pairings(*self._debug_originals, *first_estimates)
        x, y = (1, 0) if swapped[0] > direct[0] else (0, 1)
        pixel_stages = [
            (label, self._debug_pixel_value(pair[x]), self._debug_pixel_value(pair[y]))
            for label, *pair in stages
        ]
        decoded = (decoded1, decoded2)
        self.graphicator.crop8_debug_trajectory(
            pixel_stages,
            mixed=mixed,
            decoded=(self._debug_pixel_value(decoded[x]), self._debug_pixel_value(decoded[y])),
            target=tuple(self._debug_pixel_value(source) for source in self._debug_originals),
            limits=self._debug_trajectory_limits(mixed),
            pixel=self._debug_pixel,
            source_classes=self._debug_source_classes(projected[x], projected[y]),
            estimation_order=(x + 1, y + 1),
            title=f"{type(self).__name__} | Mezcla 1 | Iteración {self.iteration + 1}",
        )

    def _debug_source_classes(self, projected1, projected2):
        def class_name(label):
            if label is None:
                return "sin dato"
            values = np.asarray(label)
            index = int(values.item()) if values.size == 1 else int(values.argmax())
            return str(index) if self._debug_class_names is None else str(self._debug_class_names[index])

        classes = []
        for real, estimate in zip(self._debug_source_labels, (projected1, projected2)):
            scores = self.predictor(self._predictor_input(estimate[:1]), training=False)[0]
            classes.append((class_name(real), class_name(np.asarray(scores).argmax())))
        return classes

    def _debug_trajectory_limits(self, mixed):
        if mixed <= 0.5:
            return -0.05, 1.05

        delta = float(self.model_params["delta"])
        gamma = float(self.model_params["gamma"])
        # Intervalos para máscara ∈ [0, mezcla] y salida del CVAE ∈ [0, 1].
        masked_term = sorted((0, (1 - gamma / 2) * mixed))

        def gamma_bounds(other_bounds):
            other_term = sorted(-gamma / 2 * value for value in other_bounds)
            return tuple(gamma * mixed + masked + other for masked, other in zip(masked_term, other_term))

        def delta_bounds(gamma_estimate_bounds):
            gamma_term = sorted((1 - delta) * value for value in gamma_estimate_bounds)
            decoded_term = sorted((0, delta))
            return tuple(estimate + decoded for estimate, decoded in zip(gamma_term, decoded_term))

        after_gamma1 = gamma_bounds((0, 1))
        after_delta1 = delta_bounds(after_gamma1)
        after_gamma2 = gamma_bounds(after_delta1)
        after_delta2 = delta_bounds(after_gamma2)
        values = (0, 1, *after_gamma1, *after_delta1, *after_gamma2, *after_delta2)
        lower, upper = min(values), max(values)
        margin = 0.05 * (upper - lower)
        return lower - margin, upper + margin

    def enforce_mixture(self, decoded1, decoded2):
        a = self.model_params["alpha_mix"]
        x, y = self.source1_estimation, self.source2_estimation

        mixed = self.mixed_input
        distance1 = tf.abs(x - decoded1)
        distance2 = tf.abs(y - decoded2)
        total_distance = distance1 + distance2
        fraction1 = tf.math.divide_no_nan(distance1, total_distance)
        fraction1 = tf.where(total_distance > 0, fraction1, 0.5)

        error = a * (x + y) - mixed
        projected = x - fraction1 * error / a
        lower = tf.maximum(0., (mixed - a) / a)
        upper = tf.minimum(1., mixed / a)
        x = tf.clip_by_value(projected, lower, upper)
        y = (mixed - a * x) / a

        self.source1_estimation, self.source2_estimation = x, y
