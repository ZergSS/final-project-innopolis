"""Модуль обогащения справочника промышленного оборудования через Web Scraping.

Извлекает паспортные нормативы эксплуатации (максимальный ресурс инструмента,
предельный крутящий момент, критический перегрев) для классов оборудования L / M / H
и записывает их в Online Feature Store.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Any

import httpx

from feature_store.online import OnlineFeatureStore

logger = logging.getLogger("feature_store.scraper")

# Эталонная HTML-страница каталога промышленных станков (используется при офлайн-запуске)
FALLBACK_SPECS_HTML = """
<!DOCTYPE html>
<html lang="ru">
<body>
  <table id="machine-specs">
    <thead>
      <tr>
        <th>machine_type</th>
        <th>quality_grade</th>
        <th>max_tool_wear_min</th>
        <th>max_torque_nm</th>
        <th>max_temp_delta_k</th>
        <th>maintenance_interval_h</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>L</td>
        <td>Low (стандартная серия)</td>
        <td>200</td>
        <td>65.0</td>
        <td>8.5</td>
        <td>120</td>
      </tr>
      <tr>
        <td>M</td>
        <td>Medium (усиленная серия)</td>
        <td>220</td>
        <td>72.0</td>
        <td>9.5</td>
        <td>160</td>
      </tr>
      <tr>
        <td>H</td>
        <td>High (прецизионная серия)</td>
        <td>240</td>
        <td>80.0</td>
        <td>10.5</td>
        <td>200</td>
      </tr>
    </tbody>
  </table>
</body>
</html>
"""


@dataclass(frozen=True, slots=True)
class MachineSpecification:
    """Паспортные эксплуатационные нормативы для класса оборудования."""

    machine_type: str
    quality_grade: str
    max_tool_wear_min: int
    max_torque_nm: float
    max_temp_delta_k: float
    maintenance_interval_h: int


class _HtmlTableParser(HTMLParser):
    """Лёгкий парсер HTML-таблиц без лишних внешних зависимостей."""

    def __init__(self) -> None:
        super().__init__()
        self.in_td = False
        self.in_th = False
        self.current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("td", "th"):
            self.in_td = True
            self.current_cell: list[str] = []
        elif tag == "tr":
            self.current_row = []

    def handle_data(self, data: str) -> None:
        if self.in_td:
            self.current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self.in_td:
            self.in_td = False
            self.current_row.append("".join(self.current_cell).strip())
        elif tag == "tr" and self.current_row:
            self.rows.append(self.current_row)


def parse_specs_from_html(html_content: str) -> dict[str, MachineSpecification]:
    """Извлекает нормативы классов L / M / H из HTML-таблицы."""
    parser = _HtmlTableParser()
    parser.feed(html_content)

    if len(parser.rows) < 2:
        raise ValueError("В HTML-документе не найдена таблица технических нормативов")

    headers = [h.lower() for h in parser.rows[0]]
    specs: dict[str, MachineSpecification] = {}

    for row in parser.rows[1:]:
        if len(row) != len(headers):
            continue
        record = dict(zip(headers, row))
        m_type = record["machine_type"].strip().upper()
        specs[m_type] = MachineSpecification(
            machine_type=m_type,
            quality_grade=record["quality_grade"],
            max_tool_wear_min=int(record["max_tool_wear_min"]),
            max_torque_nm=float(record["max_torque_nm"]),
            max_temp_delta_k=float(record["max_temp_delta_k"]),
            maintenance_interval_h=int(record["maintenance_interval_h"]),
        )

    return specs


async def fetch_and_enrich_specs(
    source_url: str | None = None,
    store: OnlineFeatureStore | None = None,
    timeout_sec: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """Загружает HTML-каталог по HTTP (или из резервного источника) и обновляет Redis."""
    html_text = FALLBACK_SPECS_HTML
    if source_url:
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                response = await client.get(source_url)
                response.raise_for_status()
                html_text = response.text
                logger.info("HTML-справочник успешно загружен с %s", source_url)
        except httpx.HTTPError as exc:
            logger.warning("Не удалось загрузить %s (%s), используется локальный справочник", source_url, exc)

    parsed = parse_specs_from_html(html_text)
    serialized = {m_type: asdict(spec) for m_type, spec in parsed.items()}

    if store is not None and store.health_check():
        store.put_machine_specs(serialized)
        logger.info("Справочник нормативов (%d классов) записан в Online Feature Store", len(serialized))

    return serialized