"""Base error for problems the user can fix; the CLI reports these without a traceback."""


class SkepticError(Exception):
    pass
