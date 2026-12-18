"""Funções simples para localizar os arquivos CESM."""

import re
from pathlib import Path
from collections.abc import Iterable

MEMBER_PATTERN = re.compile(r"\.(\d{2})\.nc$")


def discover_files(directory: Path) -> list[Path]:
    """Lista, em ordem, os NetCDFs existentes em um diretório."""
    return sorted(directory.glob("*.nc")) if directory.is_dir() else []


def member_from_filename(path: Path) -> int | None:
    """Extrai o número do membro no final do nome do arquivo."""
    match = MEMBER_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def discover_member_files(
    directory: Path,
    expected_members: Iterable[int],
) -> list[Path]:
    """Localiza exatamente os membros pedidos e ignora produtos ``ensmean``."""

    expected = tuple(expected_members)
    by_member: dict[int, Path] = {}
    for path in discover_files(directory):
        member = member_from_filename(path)
        if member is None:
            continue
        if member in by_member:
            raise ValueError(f"Membro {member:02d} repetido em {directory}")
        by_member[member] = path

    missing = [member for member in expected if member not in by_member]
    unexpected = sorted(set(by_member) - set(expected))
    if missing or unexpected:
        raise FileNotFoundError(
            f"Membros inválidos em {directory}: ausentes={missing}, "
            f"inesperados={unexpected}"
        )
    return [by_member[member] for member in expected]
