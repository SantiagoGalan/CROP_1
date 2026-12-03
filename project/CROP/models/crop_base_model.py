from operator import index

import numpy as np
from project.helper.save_data import resolve_unmix_save_path, save_unmix_data
from project.helper.graphics.graphics import Graphics
from project.metrics.metrics import Metrics
from abc import abstractmethod, ABC
from project.loader import Loader

"""
x_mix_orig → mixed_input
(the initial mixture of both sources)

x → source1_gt
(ground truth image of source 1)

x_1 → source2_gt
(ground truth image of source 2)

y → source1_cond
(conditioning vector/label for source 1)

y_1 → source2_cond
(conditioning vector/label for source 2)

x_mix_filtrado_1 → reconstructed_source1
(filtered estimate of source 1)

x_mix_filtrado_2 → reconstructed_source2
(filtered estimate of source 2)

x_decoded_1 → mask_source1
(decoder mask/activation applied to mixture for source 1)

x_decoded_2 → mask_source2
(decoder mask/activation applied to mixture for source 2)

x__x → init_placeholder
(zeros tensor used for initialization)

x_best_predicted_1 → best_prediction_source1
(final refined reconstruction of source 1 after evaluation)
"""


class CropBaseModel(ABC):
    """
    Esto es una clase abstracta. Para crear un modelo nuevo hay que crear una clase nueva que hereder de esta
    y definir las funciones filter y decode.
    
    """
    def __init__(
        self,
        predictor,
        cvae=None,
        *,
        lat=None,
        inter=None,
        dataset=None,
        cvae_name=None,
    ):

        self.predictor = predictor

        # Caso 1: CVAE ya cargado
        if cvae is not None:
            self.cvae = cvae

        # Caso 2: nombre base del CVAE
        elif cvae_name is not None:
            self.cvae = Loader.cvae(model_name=cvae_name)

        # Caso 3: parámetros clásicos
        elif lat is not None and inter is not None and dataset is not None:
            self.cvae = Loader.cvae(
                model_name=f"int_{inter}_lat_{lat}_{dataset}.keras",
            )

        else:
            raise ValueError(
                "Debes pasar un cvae, cvae_name o (lat, inter, dataset)"
            )

        #parametos por defecto
        self.default_params = {
            "alpha_1": -2,
            "alpha_2": -22,
            "bias": 0.22,
            "slope": 22,
            "gamma": 0.33,
            "alpha_mix": 0.5,
            "beta": 1,
            "iteraciones":10
        }
        self.name = self.cvae.name
        self.model_params = self.default_params
        #modulos de calculos/graficos
        self.graphicator = Graphics
        self.metrics_cal = Metrics
        #datos de la úlitma pasada
        self.mix_input=None
        self.mask1=None
        self.mask2=None
        self.source1_estimation=None
        self.source2_estimation=None
        self.predictions1=None
        self.predictions2=None
        self.iteration=0
        ##metricas
        self.metrics={}
        
        

    @abstractmethod
    def filter(self,mixed_input, filter_1):
        
        """
        Input:mixed_input, filter_1, params

        filter_1: Cambiar nombre. estimación de alguna fuente 
        mixed_input: Input original

        Return: x_mix_filter_1, mask_source1, condition_encoder

        x_mix_filter_1: Nuevo estimación de la fuente que no se usa de input. Tiene que tener las mismas dimensiones que filer_1
        mask_source1: Mascara de la fuente nueva. Tiene que tener las mismas dimensiones que filer_1
        condition_encoder: Predicción de la clase de la fuente que se estimó. Las dimensiones [n_imagenes,n_clases]
        """

        pass

    @abstractmethod
    def decode(self):
        """
        Input:
        mixed_input: Mezcla original.
        reconstructed_source1: Estimación de la fuente 1. 
        reconstructed_source2: Estimación de la fuente 2.
        params: Parámetros opcionales para la decodificación. 

        Return:

        mask_source1: Actualización Máscara 1. Dim: Igual que las mezclas
        mask_source2: Actualización Máscara 2. Dim: Igual que las mezclas
        reconstructed_source1: Actualización de la reconstrucción de la fuente 1 Dim: Igual que las mezclas
        reconstructed_source2: Actualización de la reconstrucción de la fuente 2 Dim: Igual que las mezclas
        predictions_1: Predicción de la clase 1. [n_imagenes, n_clases]
        predictions_2: Predicción de la clase 2. [n_imagenes, n_clases]
        

        """
        pass

    def mix(self,source1_gt,source2_gt,mix_params):
        
        average_image = mix_params["alpha_mix"] * source1_gt.astype(np.float32) + (
            1 - mix_params["alpha_mix"]
        ) * source2_gt.astype(np.float32)
        
        self.mixed_input = (average_image)
        self.mask1 = (average_image)
        self.mask2 = (average_image)
        self.source1_estimation = (average_image)
        self.source2_estimation = (average_image)
        self._debug_source_labels = (None, None)
        self._debug_class_names = None
        
        return average_image

    def _set_debug_labels(self, source1_labels, source2_labels, class_names=None):
        if self.model_params.get("debug"):
            self._debug_source_labels = tuple(
                labels[0] if labels is not None else None for labels in (source1_labels, source2_labels)
            )
            self._debug_class_names = class_names

    def _new_debug_stages(self):
        if self.model_params.get("debug"):
            return [], []
        return None, None

    @staticmethod
    def _record_debug_stages(debug_stages, *stages):
        if debug_stages is not None:
            debug_stages.extend(stages)

    def _record_filter_debug(self, debug_stages, other, residual, decoded, mask, estimate):
        self._record_debug_stages(
            debug_stages,
            ("Otra fuente\n(entrada al filtro)", other),
            ("Residual\n(entrada al autoencoder)", residual),
            ("Salida del autoencoder", decoded),
            ("Máscara", mask),
            ("Estimación\n(después de la máscara)", estimate),
        )

    def _show_debug_stages(self, source1_stages, source2_stages, **plot_options):
        if source1_stages is not None:
            self.graphicator.crop2_debug_plot(
                source1_stages + source2_stages,
                title=f"{type(self).__name__} | Mezcla 1 | Iteración {self.iteration + 1}",
                **plot_options,
            )

    def _finalize_estimates(self):
        """Apply any model-specific adjustment after the separation iterations."""

    def _predictor_input(self, images):
        """Prepare images for the classifier."""
        return images

    def _compute_all_metrics(self, gt1, gt2, lbl1, lbl2):

        bpsnr_mean_est, bpsnr_std_est = self.metrics_cal.batched_psnr(
            gt1=gt1, gt2=gt2,
            gen1=self.source1_estimation, gen2=self.source2_estimation
        )

        bpsnr_mean_mask, bpsnr_std_mask = self.metrics_cal.batched_psnr(
            gt1=gt1, gt2=gt2,
            gen1=self.mask1, gen2=self.mask2
        )

        ssim_mean, ssim_std = self.metrics_cal.batched_ssim(
            gt1=gt1, gt2=gt2,
            gen1=self.source1_estimation, gen2=self.source2_estimation
        )

        acc_at_least_one, acc_both = self.metrics_cal.accuracys(
            gt1=lbl1, gt2=lbl2,
            p1=self.predictions1, p2=self.predictions2
        )

        best_prediction_source1 = self.metrics_cal.best_predicctions(
            gt1, gt2, lbl1, lbl2
        )

        return {
            "recon_bpsnr": (bpsnr_mean_est, bpsnr_std_est),
            "mask_bpsnr": (bpsnr_mean_mask, bpsnr_std_mask),
            "ssim": (ssim_mean, ssim_std),
            "acc_at_least_one": acc_at_least_one,
            "acc_both": acc_both,
            "best_prediction_source1": best_prediction_source1,
        }

    def _format_dict_for_printing(self, data):

        formatted = {}
        for k, v in data.items():

            if k in ("predictions_1", "predictions_2", "best_prediction_source1"):
                continue

            if isinstance(v, tuple) and len(v) == 2: #si hay 2 metricas con media y std
                mean, std = v
                formatted[k] = f"mean: {mean:.3f}  std:{std:.3f}"

            elif isinstance(v, (int, float)):
                formatted[k] = f"{v:.3f}"

            else:
                formatted[k] = str(v)

        return formatted


    def _print_named_table(self, data):
        data = self._format_dict_for_printing(data)
        max_key_len = max(len(k) for k in data.keys())

        for key, value in data.items():
            print(f"{key.ljust(max_key_len)} : {value}")

    def unmix(
    self,
    source1_gt,
    source2_gt,
    source1_labels,
    source2_labels,
    iterations=10,
    show_image=False,
    show_metrics=True,
    save_path=None,
    params=None,
    labels=None,
    show_all_curves=False,
    show_acc_curve=False,
    show_ssim_curve=False,
    show_psnr_curve=False,
    save_all_curves=False,
    save_acc_curve=False,
    save_ssim_curve=False,
    save_psnr_curve=False,
    curves_save_path=None,
    data_save_path=None,
    run_metadata=None,
    data_save_dir=None,
    notebook_name=None,
    *,
    debug=False,
    debug_pixel=None,
):
        """Run separation; optionally persist plotting data and run metadata as JSON.

        data_save_path also records all iteration curves without requiring plots.
        Non-finite numbers are encoded as {"__float__": "inf"/"-inf"/"nan"}.
        debug displays intermediate images of the first mixture at each
        iteration and a final summary of class detections across all mixtures.
        In CROP8, debug_pixel selects the analyzed (row, column)
        using zero-based indices. The default is (14, 14).
        """

        # -------------------- params --------------------
        self.model_params = {**self.default_params.copy(), **(params or {})}
        if debug:
            self.model_params["debug"] = True
        pixel = None
        if self.model_params.get("debug") and debug_pixel is not None:
            try:
                row, column = map(index, debug_pixel)
            except (TypeError, ValueError) as exc:
                raise ValueError("debug_pixel debe ser un par (fila, columna) de enteros") from exc
            if not (0 <= row < 28 and 0 <= column < 28):
                raise ValueError("Los índices de debug_pixel deben estar entre 0 y 27")
            pixel = (row, column)
        initial_params = self.model_params.copy()
        data_save_path = resolve_unmix_save_path(
            data_save_path,
            data_save_dir=data_save_dir,
            notebook_name=notebook_name,
            model_name=getattr(self.cvae, "loaded_model_name", self.cvae.name),
            crop_name=type(self).__name__,
            initial_params=initial_params,
        )

        # -------------------- mix --------------------
        self.mix(source1_gt, source2_gt, self.model_params)
        if pixel is not None:
            self._debug_pixel = pixel
        self._set_debug_labels(source1_labels, source2_labels, labels)

        # -------------------- flags --------------------
        curves_requested = (
        data_save_path is not None
        or show_all_curves
        or show_acc_curve
        or show_ssim_curve
        or show_psnr_curve
        or save_all_curves
        or save_acc_curve
        or save_ssim_curve
        or save_psnr_curve
         )

        # -------------------- iteraciones --------------------
        if curves_requested:
            curves = self._collect_iteration_curves(
                source1_gt=source1_gt,
                source2_gt=source2_gt,
                source1_cond=source1_labels,
                source2_cond=source2_labels,
                iterations=iterations,
                track_acc=(
                    data_save_path is not None
                    or show_acc_curve
                    or show_all_curves
                    or save_acc_curve
                    or save_all_curves
                ),
                track_ssim=(
                    data_save_path is not None
                    or show_ssim_curve
                    or show_all_curves
                    or save_ssim_curve
                    or save_all_curves
                ),
                track_psnr=(
                    data_save_path is not None
                    or show_psnr_curve
                    or show_all_curves
                    or save_psnr_curve
                    or save_all_curves
                ),
                track_all=data_save_path is not None or show_all_curves or save_all_curves,
            )
        else:
            for i in range(iterations):
                #print("numero de iteracion: ",i)
                self.iteration=i
                self.decode()
                if self.should_stop_iterations():
                    break
            curves = None

        if iterations > 0:
            self._finalize_estimates()

        # -------------------- predicciones finales --------------------
        # Evaluar las imagenes finales: filter puede devolver la prediccion
        # de la entrada del encoder, anterior a las correcciones de salida.
        self.predictions1 = self.predictor.predict(
            self._predictor_input(self.source1_estimation), verbose=False
        )
        self.predictions2 = self.predictor.predict(
            self._predictor_input(self.source2_estimation), verbose=False
        )

        # -------------------- métricas finales --------------------
        metrics = self._compute_all_metrics(
            source1_gt, source2_gt, source1_labels, source2_labels
        )

        # -------------------- resultado --------------------
        result = {
            "predictions_1": self.predictions1,
            "predictions_2": self.predictions2,
            "model_params": self.model_params,
            **{
                k: metrics[k]
                for k in (
                    "recon_bpsnr",
                    "ssim",
                    "mask_bpsnr",
                    "acc_at_least_one",
                    "acc_both",
                )
            },
        }

        if curves is not None:
            result.update({
                "acc_both_plot": curves.get("acc_both", []),
                "acc_at_least_one_plot": curves.get("acc_at_least_one", []),
                "ssim_plot": curves.get("ssim", []),
                "psnr_plot": curves.get("recon_bpsnr", []),
            })

        if data_save_path is not None:
            save_unmix_data(
                data_save_path,
                model={
                    "crop_class": f"{type(self).__module__}.{type(self).__name__}",
                    "cvae": getattr(self.cvae, "loaded_model_name", self.cvae.name),
                    "predictor": getattr(self.predictor, "loaded_model_name", self.predictor.name),
                },
                iterations=iterations,
                initial_params=initial_params,
                final_params=self.model_params,
                curves=curves,
                metrics=metrics,
                images={
                    "mixed_input": self.mixed_input,
                    "source1_gt": source1_gt,
                    "source2_gt": source2_gt,
                    "source1_labels": source1_labels,
                    "source2_labels": source2_labels,
                    "source1_estimation": self.source1_estimation,
                    "source2_estimation": self.source2_estimation,
                    "mask1": self.mask1,
                    "mask2": self.mask2,
                    "predictions1": self.predictions1,
                    "predictions2": self.predictions2,
                    "class_labels": labels,
                },
                notebook_name=notebook_name,
                run_metadata=run_metadata,
            )

        # -------------------- imagen --------------------
        if show_image:
            self.graphicator.complete_plot(
                self.mixed_input,
                source1_gt,
                source2_gt,
                source1_labels,
                source2_labels,
                self.source1_estimation,
                self.source2_estimation,
                self.mask1,
                self.mask2,
                self.predictions1,
                self.predictions2,
                metrics["best_prediction_source1"],
                model_params=self.model_params,
                metrics=metrics,
                save_path=save_path,
                class_labels=labels
            )

        # -------------------- curvas --------------------
        plot_requested = (
            show_all_curves
            or show_acc_curve
            or show_ssim_curve
            or show_psnr_curve
        )

        if plot_requested:
            plot_data = {}

            if show_acc_curve or show_all_curves:
                plot_data["accuracy"] = {
                    "acc_both": curves["acc_both"],
                }
                plot_data["accuracy_at_least_one"] = {
                    "accuracy_at_least_one": curves["acc_at_least_one"],
                }
                

            if show_ssim_curve or show_all_curves:
                plot_data["ssim"] = {
                    "ssim": curves["ssim"],
                }

            if show_psnr_curve or show_all_curves:
                plot_data["psnr"] = {
                    "recon_psnr": curves["recon_bpsnr"],
                }

            self.graphicator.curves_plot(
                plot_data,
                model_params=self.model_params,
                title=f"{self.name}",
                save_path=curves_save_path,
            )

        # -------------------- print --------------------
        if show_metrics:
            print("\n======= PARÁMETROS DEL MODELO =====================")
            self._print_named_table(self.model_params)

            print("\n============= MÉTRICAS ===========================")
            self._print_named_table(metrics)
            print("==================================================\n")

        if self.model_params.get("debug"):
            present, detected = self.metrics_cal.class_detection_counts(
                source1_labels, source2_labels, self.predictions1, self.predictions2
            )
            class_names = labels if labels is not None else range(len(present))
            print("\nDetección por clase en las mezclas")
            print(f"{'Clase':<20} {'Presentes':>10} {'Detectadas':>11} {'%':>7}")
            for name, total, correct in zip(class_names, present, detected):
                rate = f"{correct / total:.1%}" if total else "—"
                print(f"{str(name):<20} {total:>10} {correct:>11} {rate:>7}")

        # -------------------- reset --------------------
        self.model_params = self.default_params.copy()

        return result

    def _params_text(self, model_params):
        parts = []
        for k, v in model_params.items():
            if isinstance(v, (int, float, np.floating)):
                parts.append(f"{k}={float(v):.3f}")
            else:
                parts.append(f"{k}={v}")
        return " | ".join(parts)

    def _collect_iteration_curves(
        self,
        source1_gt,
        source2_gt,
        source1_cond,
        source2_cond,
        iterations,
        track_acc=False,
        track_ssim=False,
        track_psnr=False,
        track_all=False,
    ):
        curves = {
            "acc_at_least_one": [],
            "acc_both": [],
            "ssim": [],
            "recon_bpsnr": [],
            "mask_bpsnr": [],
        }

        for i in range(iterations):
            self.iteration=i
            self.decode()

            if track_acc:
                self.predictions1 = self.predictor.predict(
                    self._predictor_input(self.source1_estimation), verbose=False
                )
                self.predictions2 = self.predictor.predict(
                    self._predictor_input(self.source2_estimation), verbose=False
                )

                acc_at_least_one, acc_both = self.metrics_cal.accuracys(
                    gt1=source1_cond,
                    gt2=source2_cond,
                    p1=self.predictions1,
                    p2=self.predictions2,
                )
                curves["acc_both"].append(acc_both)
                curves["acc_at_least_one"].append(acc_at_least_one)
                
            if track_ssim or track_all:
                ssim_mean, _ = self.metrics_cal.batched_ssim(
                    gt1=source1_gt,
                    gt2=source2_gt,
                    gen1=self.source1_estimation,
                    gen2=self.source2_estimation,
                )
                curves["ssim"].append(ssim_mean)

            if track_psnr or track_all:
                recon_psnr_mean, _ = self.metrics_cal.batched_psnr(
                    gt1=source1_gt,
                    gt2=source2_gt,
                    gen1=self.source1_estimation,
                    gen2=self.source2_estimation,
                )
                curves["recon_bpsnr"].append(recon_psnr_mean)

                if track_all:
                    mask_psnr_mean, _ = self.metrics_cal.batched_psnr(
                        gt1=source1_gt,
                        gt2=source2_gt,
                        gen1=self.mask1,
                        gen2=self.mask2,
                    )
                    curves["mask_bpsnr"].append(mask_psnr_mean)

            if self.should_stop_iterations():
                break

        return curves

    def should_stop_iterations(self):
        """Las variantes pueden detener el bucle después de una iteración."""
        return False

    def metric_curve(
        self,
        source1_gt,
        source2_gt,
        source1_cond,
        source2_cond,
        iterations=3,
        params=None,
        name=None,
        show_acc_curve=False,
        show_ssim_curve=False,
        show_psnr_curve=False,
        show_all_curves=False,
        save_path=None,
    ):
        self.model_params = {**self.default_params.copy(), **(params or {})}
        self.mix(source1_gt, source2_gt, self.model_params)
        self._set_debug_labels(source1_cond, source2_cond)

        curves = self._collect_iteration_curves(
            source1_gt=source1_gt,
            source2_gt=source2_gt,
            source1_cond=source1_cond,
            source2_cond=source2_cond,
            iterations=iterations,
            track_acc=show_acc_curve or show_all_curves,
            track_ssim=show_ssim_curve or show_all_curves,
            track_psnr=show_psnr_curve or show_all_curves,
            track_all=show_all_curves,
        )

        plot_data = {}
        if show_acc_curve or show_all_curves:
            plot_data["accuracy"] = {
                "acc_at_least_one": curves["acc_at_least_one"],
                "acc_both": curves["acc_both"],
            }
        if show_ssim_curve or show_all_curves:
            plot_data["ssim"] = {
                "ssim": curves["ssim"],
            }
        if show_psnr_curve or show_all_curves:
            plot_data["psnr"] = {
                "recon_bpsnr": curves["recon_bpsnr"],
            }
            if show_all_curves and len(curves["mask_bpsnr"]) > 0:
                plot_data["psnr"]["mask_bpsnr"] = curves["mask_bpsnr"]

        if plot_data:
            self.graphicator.curves_plot(
                plot_data,
                model_params=self.model_params,
                title=name or f"Curvas - {self.name}",
                save_path=save_path,
            )

        self.model_params = self.default_params.copy()
        return curves
    
    
    def reconstruction_by_condition(self,x_input):
        """
        Muestra cómo se reconstruye una imagen de entrada bajo las 10 condiciones posibles (0 a 9).
        """
        x_input = np.expand_dims(x_input, axis=0)

        x_repeated = np.repeat(x_input, repeats=10, axis=0)

        one_hot_conditions = np.eye(10)  # I(10, 10)

        z_mean, z_log_var, z = self.cvae.encoder.predict([x_repeated, one_hot_conditions])

        recons = self.cvae.decoder.predict([z, one_hot_conditions])
        
        Graphics.reconstruction_by_condition(recons)

