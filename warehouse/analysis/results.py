from pathlib import Path
from . import controllers, communication, interruptions, tradeoffs, operations, orders


def calculate():
    Path("output/statistics").mkdir(exist_ok=True)
    for analysis in (
        controllers,
        communication,
        interruptions,
        tradeoffs,
        operations,
        orders,
    ):
        analysis.calculate()
