from rich.console import Console
from rich.table import Table
from rich import box
import logging, sys

_console = Console()

def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )

def kv_table(title: str, mapping: dict) -> None:
    table = Table(title=title, box=box.SIMPLE_HEAVY)
    table.add_column("Key")
    table.add_column("Value")
    for k, v in mapping.items():
        table.add_row(str(k), str(v))
    _console.print(table)
