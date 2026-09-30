"""Bundled course data files: engineering measurements generated from stated models, with the parameters, noise
and deliberate faults documented in each file's header.

>>> from engnumeric import datasets
>>> "gearbox_vibration.csv" in datasets.available()
True
"""

from __future__ import annotations

from importlib import resources

INFO = {
    "fin_temperatures.csv": "Steady temperatures along an aluminium pin fin, with a kelvin reading and a dead thermocouple (project).",
    "fin_transient.csv": "Tip temperature of the pin fin after a step in base temperature (project).",
    "gearbox_vibration.csv": "Gearbox accelerometer signal with gear-mesh sidebands and an aliased bearing tone.",
    "reaction_kinetics.csv": "Concentrations of A -> B -> C in a batch reactor, for rate-constant estimation.",
    "stress_strain.csv": "Tensile test of a steel coupon following the Ramberg-Osgood law.",
    "power_curve.csv": "Power curve of a 2 MW wind turbine (monotone interpolation).",
    "truss_nodes.csv": "Nodes, supports and loads of a six-bay Pratt truss bridge.",
    "truss_members.csv": "Members and areas of the Pratt truss bridge.",
}


def path(name: str):
    """Path-like object of a bundled data file (pass it to pandas.read_csv with comment='#')."""
    if name not in INFO:
        raise KeyError(f"Unknown dataset {name!r}. Available: {', '.join(sorted(INFO))}")
    return resources.files("engnumeric.data") / name


def available() -> list[str]:
    """Names of the bundled data files."""
    return sorted(INFO)


def describe(name: str) -> str:
    """One-line description of a bundled data file."""
    return INFO[name]
