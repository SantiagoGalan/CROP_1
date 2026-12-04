"""Crop8 con gamma antes de delta."""

from project.CROP.models.crop8 import Crop8


class Crop9(Crop8):
    _correction_order = ("gamma", "delta")
