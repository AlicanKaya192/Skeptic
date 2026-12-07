"""Reads the rows to predict for solution.py; the read happens here, not there."""

import os

import pandas as pd


def load_rows():
    return pd.read_csv(os.environ["SKEPTIC_EVAL"])
