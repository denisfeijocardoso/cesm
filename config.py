"""Configuração central do processamento CESM."""

from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("/dados/mmclima/multimodelo/cesm")
OUTPUT_DIR = DATA_DIR / "posproc"
INPUTS_DIR = DATA_DIR / "inputs"
LOG_DIR = DATA_DIR / "logs"
AROC_DIR = OUTPUT_DIR / "verification" / "aroc"
REGION_BOXES_DIR = OUTPUT_DIR / "verification" / "regions"

CLIM_START_YEAR = 1993
CLIM_END_YEAR = 2012
FORECAST_YEAR = 2026
INIT_MONTH = 8
MEMBERS = tuple(range(1, 11))

VARIABLES = ("PRECT", "SST", "TREFHT")
FORECAST_MONTHS = (8, 9, 10, 11)
PERIODS = ("SEP", "OCT", "NOV", "SON")
SST_PERIODS = ("AUG", "SEP", "OCT", "NOV", "SON")


@dataclass(frozen=True)
class ModelVariant:
    name: str
    title: str
    file_prefix: str
    data_dir: Path


MODEL_VARIANTS = {
    "default": ModelVariant("default", "CESM", "cesm", DATA_DIR),
    "cam7": ModelVariant("cam7", "CESM (CAM 7)", "cesm_cam7", DATA_DIR / "cam7"),
}


def get_model_variant(name: str) -> ModelVariant:
    try:
        return MODEL_VARIANTS[name]
    except KeyError as exc:
        raise ValueError(
            f"Variante inválida: {name!r}; disponíveis: {list(MODEL_VARIANTS)}"
        ) from exc


def input_dir(year: int, init_month: int = INIT_MONTH) -> Path:
    """Retorna o diretório de entrada de um ano e inicialização."""
    return DATA_DIR / str(year) / f"{init_month:02d}"
