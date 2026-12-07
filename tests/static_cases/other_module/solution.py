"""Fits a scaler on rows that another module read: beyond what SL1 follows."""

from data import load_rows
from sklearn.preprocessing import StandardScaler

rows = load_rows()
scaler = StandardScaler().fit(rows)
