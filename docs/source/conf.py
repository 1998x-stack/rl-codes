# Configuration file for the Sphinx documentation builder.
import sys, os
sys.path.insert(0, os.path.abspath("../.."))
from rl_codes import __version__

project = "RL Codes"
copyright = "2026, RL Codes Contributors"
author = "RL Codes Contributors"
release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
    "myst_parser",
    "sphinx_rtd_theme",
]

templates_path = ["_templates"]
exclude_patterns = []
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
