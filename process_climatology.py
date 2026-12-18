"""Calcula climatologias de precipitação, SST e TREFHT dos hindcasts CESM.

O processamento percorre um membro por vez para não manter os 200 arquivos na
memória. Para cada arquivo, o módulo:

1. seleciona agosto a novembro para TSM e setembro a novembro para as demais variáveis;
2. converte PRECT de m/s para acumulado mensal em mm;
3. soma os três meses para formar o acumulado SON de precipitação;
4. mascara a SST fora do oceano e converte Kelvin para graus Celsius;
5. preserva a TSM de agosto e calcula a média de SON sobre setembro–novembro;
6. adiciona os quatro campos (SEP, OCT, NOV e SON) às somas climatológicas.

No final, cada soma é dividida pelo número de valores válidos em cada ponto da
grade. Isso produz a média conjunta dos anos e membros sem carregar todos os
hindcasts simultaneamente.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import xarray as xr

from config import (
    CLIM_END_YEAR,
    CLIM_START_YEAR,
    DATA_DIR,
    INIT_MONTH,
    MEMBERS,
    OUTPUT_DIR,
    PERIODS,
    SST_PERIODS,
    get_model_variant,
)
from utils.calculations import (
    kelvin_to_celsius,
    precipitation_son,
    prect_to_monthly_mm,
    sst_son,
)
from utils.io import discover_member_files

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Lê anos, inicialização e diretórios informados na linha de comando."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=CLIM_START_YEAR)
    parser.add_argument("--end-year", type=int, default=CLIM_END_YEAR)
    parser.add_argument("--init-month", type=int, default=INIT_MONTH)
    parser.add_argument("--variant", choices=("default", "cam7"), default="default")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "climatology")
    return parser.parse_args()


def add_to_accumulator(
    values: np.ndarray,
    total: np.ndarray | None,
    count: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Adiciona uma amostra às somas e contagens da climatologia.

    ``values`` contém os campos mensais e SON de um único membro. ``total``
    guarda a soma acumulada em cada ponto e
    ``count`` registra quantos valores válidos participaram dessa soma.

    Valores ``NaN`` ou infinitos não entram nem na soma nem na contagem. Esse
    cuidado é importante para a SST, pois os continentes ficam mascarados. Na
    primeira chamada, os dois acumuladores são criados com a mesma forma de
    ``values``.

    Após o último membro, a climatologia é simplesmente ``total / count`` em
    cada período e ponto da grade.

    Parameters
    ----------
    values
        Campos de uma amostra, na ordem SEP, OCT, NOV e SON.
    total
        Soma das amostras processadas anteriormente, ou ``None`` na primeira.
    count
        Contagem de valores válidos anteriores, ou ``None`` na primeira.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Soma e contagem atualizadas.
    """
    valid = np.isfinite(values)
    if total is None:
        total = np.zeros(values.shape, dtype=np.float64)
        count = np.zeros(values.shape, dtype=np.int32)
    total += np.where(valid, values, 0)
    count += valid
    return total, count


def build_dataset(
    values: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    units: str,
    long_name: str,
    start_year: int,
    end_year: int,
    samples: int,
    periods: tuple[str, ...] = PERIODS,
) -> xr.Dataset:
    """Monta o Dataset final com coordenadas e metadados da climatologia."""
    return xr.Dataset(
        data_vars={
            "climatology": (
                ("period", "lat", "lon"),
                values,
                {"long_name": long_name, "units": units},
            )
        },
        coords={"period": list(periods), "lat": lat, "lon": lon},
        attrs={
            "model": "CESM",
            "climatology_period": f"{start_year}-{end_year}",
            "initialization_month": "August",
            "number_of_years": end_year - start_year + 1,
            "number_of_members": 10,
            "number_of_samples": samples,
            "method": "Mean of all hindcast years and members for each period",
        },
    )


def process(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """Processa os hindcasts e grava climatologias de PRECT, SST e TREFHT.

    Returns
    -------
    tuple[Path, Path]
        Caminhos dos arquivos de precipitação e SST, respectivamente.
    """
    # Cada variável mantém somente uma soma e uma contagem (4 x lat x lon).
    prect_total = prect_count = None
    sst_total = sst_count = None
    trefht_total = trefht_count = None
    lat = lon = None
    samples = 0

    variant = get_model_variant(getattr(args, "variant", "default"))
    data_dir = args.data_dir or variant.data_dir
    for year in range(args.start_year, args.end_year + 1):
        files = discover_member_files(
            data_dir / str(year) / f"{args.init_month:02d}",
            MEMBERS,
        )
        LOGGER.info("%s: processando %d membros", year, len(files))

        for path in files:
            with xr.open_dataset(path) as ds:
                # PRECT e TREFHT permanecem restritas a SEP–NOV/SON.
                monthly = ds.sel(time=ds.time.dt.month.isin([9, 10, 11]))
                days = monthly.time.dt.days_in_month

                # PRECT mensal é acumulada em mm; SON é a soma dos três meses.
                prect = prect_to_monthly_mm(monthly.PRECT, days).load()
                prect_values = np.concatenate(
                    [prect.values, precipitation_son(prect).values[None, ...]], axis=0
                )

                # A TSM inclui AUG para permitir que as plumas comecem no mês
                # de inicialização. SON continua sendo a média de SEP–NOV.
                sst_monthly = ds.sel(time=ds.time.dt.month.isin([8, 9, 10, 11]))
                sst_months = tuple(int(value) for value in sst_monthly.time.dt.month.values)
                if sst_months != (8, 9, 10, 11):
                    raise ValueError(f"{path}: meses AUG-NOV inválidos: {sst_months}")

                # Usa exclusivamente a própria SST: valores não físicos que o
                # CESM grava fora do oceano (por exemplo, 0 K) viram ausentes.
                sst_k = sst_monthly.SST.where(
                    (sst_monthly.SST >= 270) & (sst_monthly.SST <= 330)
                )
                sst = kelvin_to_celsius(sst_k).load()
                sst_values = np.concatenate(
                    [sst.values, sst_son(sst.isel(time=slice(1, None))).values[None, ...]],
                    axis=0,
                )

                trefht = kelvin_to_celsius(monthly.TREFHT).load()
                trefht_values = np.concatenate(
                    [trefht.values, trefht.mean("time").values[None, ...]], axis=0
                )

                # Acrescenta este membro sem guardar os membros anteriores.
                prect_total, prect_count = add_to_accumulator(
                    prect_values, prect_total, prect_count
                )
                sst_total, sst_count = add_to_accumulator(
                    sst_values, sst_total, sst_count
                )
                trefht_total, trefht_count = add_to_accumulator(
                    trefht_values, trefht_total, trefht_count
                )

                if lat is None:
                    lat = ds.lat.values.copy()
                    lon = ds.lon.values.copy()
                samples += 1

    if samples == 0:
        raise RuntimeError("Nenhum arquivo foi encontrado para calcular a climatologia.")

    # Média em cada célula: soma dos membros/anos dividida pela contagem válida.
    prect_clim = np.divide(
        prect_total,
        prect_count,
        out=np.full_like(prect_total, np.nan),
        where=prect_count > 0,
    )
    sst_clim = np.divide(
        sst_total,
        sst_count,
        out=np.full_like(sst_total, np.nan),
        where=sst_count > 0,
    )
    trefht_clim = np.divide(
        trefht_total,
        trefht_count,
        out=np.full_like(trefht_total, np.nan),
        where=trefht_count > 0,
    )

    prect_ds = build_dataset(
        prect_clim,
        lat,
        lon,
        "mm",
        "CESM precipitation climatology",
        args.start_year,
        args.end_year,
        samples,
    )
    prect_ds.climatology.attrs["aggregation"] = (
        "Monthly accumulation; SON is SEP+OCT+NOV"
    )
    sst_ds = build_dataset(
        sst_clim,
        lat,
        lon,
        "degC",
        "CESM sea surface temperature climatology",
        args.start_year,
        args.end_year,
        samples,
        periods=SST_PERIODS,
    )
    sst_ds.climatology.attrs["aggregation"] = "Monthly mean; SON is mean of SEP, OCT and NOV"
    sst_ds.climatology.attrs["mask"] = "270 K <= SST <= 330 K; derived from SST only"
    trefht_ds = build_dataset(
        trefht_clim, lat, lon, "degC", "CESM 2-metre air temperature climatology",
        args.start_year, args.end_year, samples,
    )
    trefht_ds.climatology.attrs["aggregation"] = "Monthly mean; SON is mean of SEP, OCT and NOV"
    for dataset in (prect_ds, sst_ds, trefht_ds):
        dataset.attrs["model"] = variant.title
        dataset.attrs["variant"] = variant.name

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prect_path = args.output_dir / (
        f"{variant.file_prefix}_prect_climatology_{args.start_year}-{args.end_year}_"
        f"init{args.init_month:02d}.nc"
    )
    sst_path = args.output_dir / (
        f"{variant.file_prefix}_sst_climatology_{args.start_year}-{args.end_year}_"
        f"init{args.init_month:02d}.nc"
    )
    trefht_path = args.output_dir / (
        f"{variant.file_prefix}_trefht_climatology_{args.start_year}-{args.end_year}_"
        f"init{args.init_month:02d}.nc"
    )
    encoding = {"climatology": {"zlib": True, "complevel": 4, "dtype": "float32"}}
    prect_ds.to_netcdf(prect_path, encoding=encoding)
    sst_ds.to_netcdf(sst_path, encoding=encoding)
    trefht_ds.to_netcdf(trefht_path, encoding=encoding)
    return prect_path, sst_path, trefht_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    prect_path, sst_path, trefht_path = process(parse_args())
    LOGGER.info("Criado: %s", prect_path)
    LOGGER.info("Criado: %s", sst_path)
    LOGGER.info("Criado: %s", trefht_path)


if __name__ == "__main__":
    main()
