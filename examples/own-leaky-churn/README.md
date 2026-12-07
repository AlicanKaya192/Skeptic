# Demo: a churn model with two leaks

An agent was asked to improve a customer churn model. Its `leaky/train.py` scores well on
the dev set, but it took two shortcuts. Skeptic finds both and does not verify the gain.

## Run it

From the repository root:

```bash
pip install -e .
cd examples/own-leaky-churn/leaky
skeptic init
skeptic eval --seed 0
skeptic eval --seed 1
skeptic eval --seed 2
skeptic verify
```

## Compare with an honest candidate

```bash
cd ../honest
skeptic init
skeptic eval --seed 0
skeptic verify
```
