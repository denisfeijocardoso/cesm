"""Executa o fluxo completo de pós-processamento e figuras do CESM."""

import argparse
import logging
from pathlib import Path

from config import CLIM_END_YEAR, CLIM_START_YEAR, FORECAST_YEAR, INIT_MONTH, OUTPUT_DIR
from plot_anomaly_maps import process as plot_precipitation
from plot_nino34_plume import process as plot_nino34
from plot_sst_anomaly_maps import process as plot_sst
from plot_trefht_anomaly_maps import process as plot_trefht
from process_anomalies import process as process_anomalies
from process_climatology import process as process_climatology


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("default", "cam7"), default="default")
    parser.add_argument("--forecast-year", type=int, default=FORECAST_YEAR)
    parser.add_argument("--init-month", type=int, default=INIT_MONTH)
    parser.add_argument("--start-clim-year", type=int, default=CLIM_START_YEAR)
    parser.add_argument("--end-clim-year", type=int, default=CLIM_END_YEAR)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args()


def run(args: argparse.Namespace) -> list[Path]:
    climatology_dir = args.output_dir / "climatology"
    forecast_dir = args.output_dir / "forecast"
    common = {
        "variant": args.variant,
        "forecast_year": args.forecast_year,
        "init_month": args.init_month,
    }
    climatologies = process_climatology(
        argparse.Namespace(
            start_year=args.start_clim_year,
            end_year=args.end_clim_year,
            init_month=args.init_month,
            variant=args.variant,
            data_dir=args.data_dir,
            output_dir=climatology_dir,
        )
    )
    forecasts = process_anomalies(
        argparse.Namespace(
            **common,
            data_dir=args.data_dir,
            output_dir=forecast_dir,
            climatology_dir=climatology_dir,
        )
    )
    outputs = [*climatologies, *forecasts]
    if args.skip_plots:
        return outputs

    for plotter, directory in (
        (plot_precipitation, "precipitation"),
        (plot_sst, "sst"),
        (plot_trefht, "trefht"),
    ):
        outputs.extend(
            plotter(
                argparse.Namespace(
                    **common,
                    input_file=None,
                    output_dir=args.output_dir / "figures" / directory,
                )
            )
        )
    figure, table = plot_nino34(
        argparse.Namespace(
            **common,
            input_file=None,
            output_dir=args.output_dir / "figures" / "nino34",
        )
    )
    outputs.extend((figure, table))
    return outputs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    outputs = run(parse_args())
    LOGGER.info("Fluxo concluído: %d arquivos", len(outputs))


if __name__ == "__main__":
    main()
