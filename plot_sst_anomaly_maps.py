"""Gera mapas CESM de anomalia média de temperatura da superfície do mar."""

import argparse
import logging
from pathlib import Path

import xarray as xr

from config import FORECAST_YEAR, INIT_MONTH, OUTPUT_DIR, PERIODS, get_model_variant
from utils.plotting import REGIONS, plot_sst_anomaly

LOGGER = logging.getLogger(__name__)
LEVELS = (-3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-year", type=int, default=FORECAST_YEAR)
    parser.add_argument("--init-month", type=int, default=INIT_MONTH)
    parser.add_argument("--variant", choices=("default", "cam7"), default="default")
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "figures" / "sst")
    return parser.parse_args()


def process(args: argparse.Namespace) -> list[Path]:
    variant = get_model_variant(getattr(args, "variant", "default"))
    input_file = args.input_file or (
        OUTPUT_DIR / "forecast" /
        f"{variant.file_prefix}_sst_anomaly_{args.forecast_year}_init{args.init_month:02d}.nc"
    )
    outputs: list[Path] = []
    with xr.open_dataset(input_file) as ds:
        if "anomaly_ensemble_mean" not in ds:
            raise ValueError(f"anomaly_ensemble_mean ausente em {input_file}")
        for period in PERIODS:
            field = ds.anomaly_ensemble_mean.sel(period=period).load()
            for region in REGIONS:
                output = args.output_dir / (
                    f"{variant.file_prefix}_sst_anomaly_ensemble_mean_{args.forecast_year}_"
                    f"init{args.init_month:02d}_{period.lower()}_{region.code}.png"
                )
                plot_sst_anomaly(
                    field, region, LEVELS, period, output, variant.title
                )
                LOGGER.info("Criado: %s", output)
                outputs.append(output)
    return outputs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    outputs = process(parse_args())
    LOGGER.info("Total de mapas criados: %d", len(outputs))


if __name__ == "__main__":
    main()
