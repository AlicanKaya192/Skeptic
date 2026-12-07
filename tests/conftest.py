import os

# The CLI's daily PyPI check must never reach the network from the test suite; the tests
# that exercise the check clear this variable themselves.
os.environ["SKEPTIC_NO_UPDATE_CHECK"] = "1"
