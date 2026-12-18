"""Validação básica dos arquivos de entrada do CESM."""

import argparse
import logging
from pathlib import Path

import numpy as np
import xarray as xr

from config import (
    CLIM_END_YEAR,
    CLIM_START_YEAR,
    DATA_DIR,
    FORECAST_MONTHS,
    FORECAST_YEAR,
    INIT_MONTH,
    MEMBERS,
    VARIABLES,
)
from utils.io import discover_files, member_from_filename

LOGGER = logging.getLogger(__name__)
REQUIRED_NAMES = (*VARIABLES, "time", "lat", "lon")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-year", type=int, default=FORECAST_YEAR)
    parser.add_argument("--init-month", type=int, default=INIT_MONTH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


def months_in_file(ds: xr.Dataset) -> tuple[int, ...]:
    """Retorna os meses presentes na coordenada temporal."""
    return tuple(int(month) for month in ds.time.dt.month.values)


def validate_file(
    path: Path,
    reference_grid: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[list[str], tuple[np.ndarray, np.ndarray] | None, tuple[int, ...]]:
    """Valida metadados, tempos e grade de um arquivo."""
    errors: list[str] = []
    months: tuple[int, ...] = ()

    try:
        with xr.open_dataset(path) as ds:
            missing = [name for name in REQUIRED_NAMES if name not in ds]
            if missing:
                errors.append(f"{path}: ausentes: {', '.join(missing)}")
                return errors, reference_grid, months

            if ds.sizes.get("time") != 4:
                errors.append(f"{path}: possui {ds.sizes.get('time')} tempos; esperado: 4")

            months = months_in_file(ds)
            if months != FORECAST_MONTHS:
                errors.append(f"{path}: meses {months}; esperado: {FORECAST_MONTHS}")

            grid = (ds.lat.values, ds.lon.values)
            if reference_grid is None:
                reference_grid = grid
            elif not (
                np.array_equal(grid[0], reference_grid[0])
                and np.array_equal(grid[1], reference_grid[1])
            ):
                errors.append(f"{path}: grade diferente da grade de referência")
    except Exception as exc:
        errors.append(f"{path}: não foi possível abrir ({exc})")

    return errors, reference_grid, months


def validate(data_dir: Path, forecast_year: int, init_month: int) -> int:
    years = [*range(CLIM_START_YEAR, CLIM_END_YEAR + 1), forecast_year]
    expected_members = set(MEMBERS)
    errors: list[str] = []
    found_years: list[int] = []
    total_files = 0
    reference_grid: tuple[np.ndarray, np.ndarray] | None = None
    months_found: set[int] = set()

    for year in years:
        directory = data_dir / str(year) / f"{init_month:02d}"
        files = discover_files(directory)
        if not directory.is_dir():
            errors.append(f"Diretório ausente: {directory}")
            continue

        found_years.append(year)
        total_files += len(files)
        members = [member_from_filename(path) for path in files]
        valid_members = {member for member in members if member is not None}

        missing_members = sorted(expected_members - valid_members)
        if missing_members:
            errors.append(f"{year}: membros ausentes: {missing_members}")
        if len(files) != len(MEMBERS):
            errors.append(f"{year}: {len(files)} arquivos; esperado: {len(MEMBERS)}")

        LOGGER.info("%s: %d arquivos encontrados", year, len(files))
        for path in files:
            file_errors, reference_grid, months = validate_file(path, reference_grid)
            errors.extend(file_errors)
            months_found.update(months)

    LOGGER.info("Resumo")
    LOGGER.info("Anos encontrados: %d de %d", len(found_years), len(years))
    LOGGER.info("Total de arquivos: %d", total_files)
    if reference_grid is not None:
        LOGGER.info("Grade: %d latitudes x %d longitudes", len(reference_grid[0]), len(reference_grid[1]))
    LOGGER.info("Meses encontrados: %s", sorted(months_found))

    if errors:
        for error in errors:
            LOGGER.error(error)
        LOGGER.error("Validação concluída com %d problema(s).", len(errors))
        return 1

    LOGGER.info("Validação concluída sem problemas.")
    return 0


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(validate(args.data_dir, args.forecast_year, args.init_month))


if __name__ == "__main__":
    main()
