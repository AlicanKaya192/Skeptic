"""Where in the code a model learns from the rows it is asked to predict (SL1).

The probe in ``leakage`` shows that predictions depend on the other rows to predict, but
not where. This check reads the candidate's Python files without running them and names
the line where ``.fit(...)``, ``.fit_transform(...)`` or a statistic across rows
(``.mean()``, ``.median()``, ``np.std(...)`` and the like) is taken over the rows to
predict, or over training and predicted rows put together. Its effect on the score is not
measured, so the finding is a warning.

Rows are traced from where the code reads them:

- the environment: ``os.environ[...]``, ``os.environ.get(...)``, ``os.getenv(...)`` of
  ``SKEPTIC_TRAIN`` or ``SKEPTIC_EVAL``;
- argparse: ``args.<dest>`` of a flag that carries ``{train}`` or ``{eval}`` in
  ``run.command``, with ``dest`` taken from ``add_argument`` or derived from the flag;
- ``sys.argv[i]``, where ``i`` is the placeholder's position after the script in
  ``run.command``;

and on through CSV readers (``pd.read_csv`` and the like), assignments, column selection,
``.values``, ``.to_numpy()``, ``.drop()``, ``.copy()``, ``.fillna()``, ``.astype()``.
``pd.concat``, ``np.concatenate`` and ``np.vstack`` of training and predicted rows mix them.

Limits, so a silent result is no proof of honesty:

- Only the same file is read. Data read in another module, methods and ``self.x``,
  dynamic code and paths built from pieces are not followed.
- Functions of the same file are followed at most two calls deep.
- Arithmetic (``rows - mean``), loop variables and positional argparse arguments do not
  carry where rows came from; branches are read in order, as if each of them ran.
- A statistic with an axis that is not a constant is taken as one within each row.
"""

import ast
from collections.abc import Iterator
from dataclasses import dataclass, field

from skeptic.detectors.base import AuditContext, Finding, python_trees
from skeptic.detectors.leakage import DETECTOR
from skeptic.runner.base import PLACEHOLDER, PLACEHOLDERS, RunnerError, parse_command

TRAIN, EVAL = "train", "eval"
ENVIRONMENT_ROLES = {PLACEHOLDERS[role]: role for role in (TRAIN, EVAL)}
FITS = frozenset({"fit", "fit_transform"})
STATISTICS = frozenset({"mean", "median", "std", "var", "quantile", "min", "max", "mode", "sum"})
NUMPY_STATISTICS = frozenset(
    {"mean", "median", "std", "var", "quantile", "percentile", "min", "max", "sum", "average"}
    | {"nanmean", "nanmedian", "nanstd", "nanvar", "nanquantile", "nanpercentile"}
    | {"nanmin", "nanmax", "nansum", "amin", "amax"}
)
# These take the quantile before the axis.
QUANTILES = frozenset({"quantile", "percentile", "nanquantile", "nanpercentile"})
NUMPY_NAMES = frozenset({"np", "numpy"})
# Skeptic hands over CSV files, so these are the calls that turn a path into rows.
READERS = frozenset({"read_csv", "read_table", "loadtxt", "genfromtxt"})
COMBINERS = frozenset({"concat", "concatenate", "vstack"})
KEEPING_METHODS = frozenset({"to_numpy", "drop", "copy", "fillna", "astype"})
KEEPING_ATTRIBUTES = frozenset({"values", "loc", "iloc", "T"})
ACROSS_ROWS = (None, 0, "index", "rows")
MAX_HELPER_DEPTH = 2
MAX_SHOWN_CALL = 60


@dataclass(frozen=True)
class Source:
    """Rows of one role (train or eval) and how the code got hold of them."""

    role: str
    via: str


Origin = frozenset[Source]
UNKNOWN: Origin = frozenset()


@dataclass(frozen=True)
class CommandRoles:
    """Which flags and ``sys.argv`` positions of ``run.command`` carry train or eval rows."""

    flags: dict[str, str] = field(default_factory=dict)
    positions: dict[int, str] = field(default_factory=dict)


class StaticLeakageDetector:
    name = "static_leakage"

    def check(self, context: AuditContext) -> list[Finding]:
        return fit_on_eval_rows(context.sources, context.command)


def fit_on_eval_rows(sources: dict[str, str], command: str | None) -> list[Finding]:
    """Lines that fit or take a statistic over the rows to predict, one finding per line."""
    roles = command_roles(command)
    return [
        finding
        for path, tree in python_trees(sources)
        for finding in _FileTracer(path, tree, roles).findings()
    ]


def command_roles(command: str | None) -> CommandRoles:
    if command is None:
        return CommandRoles()
    try:
        argv = parse_command(command)
    except RunnerError:
        return CommandRoles()
    script = _script_index(argv)
    flags, positions = {}, {}
    for index, token in enumerate(argv):
        flag, _, value = token.partition("=") if token.startswith("-") else ("", "", token)
        role = _placeholder_role(value)
        if role is None:
            continue
        if flag:
            flags[flag] = role
            continue
        if index > 0 and argv[index - 1].startswith("-"):
            flags[argv[index - 1]] = role
        if script is not None and index > script:
            positions[index - script] = role
    return CommandRoles(flags, positions)


def _script_index(argv: list[str]) -> int | None:
    """Where ``sys.argv[0]`` sits in the command: the script, or the module after ``-m``."""
    for index, token in enumerate(argv):
        if token.endswith(".py"):
            return index
        if token == "-m" and index + 1 < len(argv):
            return index + 1
    return None


def _placeholder_role(text: str) -> str | None:
    match = PLACEHOLDER.fullmatch(text)
    return match[1] if match and match[1] in (TRAIN, EVAL) else None


class _FileTracer:
    """Follows train and eval rows through one file and records where they are fitted."""

    def __init__(self, path: str, tree: ast.Module, roles: CommandRoles) -> None:
        self.path = path
        self.tree = tree
        self.positions = {
            index: Source(role, f"sys.argv[{index}]") for index, role in roles.positions.items()
        }
        self.arguments = _argument_sources(tree, roles.flags)
        self.helpers = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.module_names: dict[str, Origin] = {}
        self.returns: dict[tuple[str, frozenset[tuple[str, Origin]], int], Origin] = {}
        self.located: dict[int, Finding] = {}

    def findings(self) -> list[Finding]:
        self._block(self.tree.body, self.module_names, depth=0)
        # Each function on its own too, so code that reads its rows inside main() is seen.
        for helper in self.helpers.values():
            parameters = dict.fromkeys(_parameter_names(helper), UNKNOWN)
            self._block(helper.body, {**self.module_names, **parameters}, depth=0)
        return [self.located[line] for line in sorted(self.located)]

    def _block(self, statements: list[ast.stmt], names: dict[str, Origin], depth: int) -> Origin:
        """Walks statements in order; returns where the rows of any ``return`` came from."""
        returned = UNKNOWN
        for statement in statements:
            if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            headers, blocks = _parts(statement)
            for header in headers:
                self._check_calls(header, names, depth)
            if isinstance(statement, ast.Return):
                returned |= self._origin(statement.value, names, depth)
            self._bind(statement, names, depth)
            for block in blocks:
                returned |= self._block(block, names, depth)
        return returned

    def _check_calls(self, node: ast.AST, names: dict[str, Origin], depth: int) -> None:
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            learned_from = self._fitted_rows(call, names, depth)
            if any(source.role == EVAL for source in learned_from):
                self._locate(call, learned_from)
            if self._is_helper_call(call):
                self._call_helper(call, names, depth)

    def _fitted_rows(self, call: ast.Call, names: dict[str, Origin], depth: int) -> Origin:
        """Rows a fit or a statistic across rows learns from; nothing for other calls."""
        func = call.func
        if not isinstance(func, ast.Attribute):
            return UNKNOWN
        if func.attr in FITS:
            return self._origin(_argument(call, 0, "X"), names, depth)
        if _is_numpy(func.value):
            if func.attr in NUMPY_STATISTICS and _across_rows(call, _axis_position(func.attr) + 1):
                return self._origin(_argument(call, 0, "a"), names, depth)
            return UNKNOWN
        if func.attr in STATISTICS and _across_rows(call, _axis_position(func.attr)):
            return self._origin(func.value, names, depth)
        return UNKNOWN

    def _locate(self, call: ast.Call, learned_from: Origin) -> None:
        if call.lineno in self.located:
            return
        self.located[call.lineno] = Finding(
            code="leakage.fit_on_eval_rows",
            detector=DETECTOR,
            severity="warning",
            evidence=_evidence(call, learned_from),
            location=f"{self.path}:{call.lineno}",
        )

    def _bind(self, statement: ast.stmt, names: dict[str, Origin], depth: int) -> None:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                self._assign(target, statement.value, names, depth)
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            self._assign(statement.target, statement.value, names, depth)

    def _assign(
        self, target: ast.expr, value: ast.expr, names: dict[str, Origin], depth: int
    ) -> None:
        if isinstance(target, ast.Name):
            names[target.id] = self._origin(value, names, depth)
        elif isinstance(target, ast.Tuple | ast.List):
            pairs = _same_length(target, value)
            for index, element in enumerate(target.elts):
                if pairs:
                    self._assign(element, value.elts[index], names, depth)
                elif isinstance(element, ast.Name):
                    names[element.id] = UNKNOWN

    def _origin(self, node: ast.expr | None, names: dict[str, Origin], depth: int) -> Origin:
        """Which training or predicted rows an expression holds, as far as it can be told."""
        if isinstance(node, ast.Name):
            return names.get(node.id, UNKNOWN)
        if isinstance(node, ast.Subscript):
            source = _environment_item(node) or self._argv_item(node)
            return frozenset({source}) if source else self._origin(node.value, names, depth)
        if isinstance(node, ast.Attribute):
            return self._attribute_origin(node, names, depth)
        if isinstance(node, ast.Call):
            return self._call_origin(node, names, depth)
        if isinstance(node, ast.List | ast.Tuple):
            return frozenset().union(*(self._origin(item, names, depth) for item in node.elts))
        if isinstance(node, ast.Starred):
            return self._origin(node.value, names, depth)
        return UNKNOWN

    def _attribute_origin(
        self, node: ast.Attribute, names: dict[str, Origin], depth: int
    ) -> Origin:
        if node.attr in self.arguments:
            return frozenset({self.arguments[node.attr]})
        if node.attr in KEEPING_ATTRIBUTES:
            return self._origin(node.value, names, depth)
        return UNKNOWN

    def _call_origin(self, call: ast.Call, names: dict[str, Origin], depth: int) -> Origin:
        source = _environment_call(call)
        if source:
            return frozenset({source})
        callee = _callee_name(call.func)
        if callee in READERS:
            return self._origin(_argument(call, 0, "filepath_or_buffer"), names, depth)
        if callee in COMBINERS:
            return self._origin(_argument(call, 0, "objs"), names, depth)
        if isinstance(call.func, ast.Attribute) and call.func.attr in KEEPING_METHODS:
            return self._origin(call.func.value, names, depth)
        if self._is_helper_call(call):
            return self._call_helper(call, names, depth)
        return UNKNOWN

    def _argv_item(self, node: ast.Subscript) -> Source | None:
        index = node.slice
        if not _is_argv(node.value) or not isinstance(index, ast.Constant):
            return None
        return self.positions.get(index.value)

    def _is_helper_call(self, call: ast.Call) -> bool:
        return isinstance(call.func, ast.Name) and call.func.id in self.helpers

    def _call_helper(self, call: ast.Call, names: dict[str, Origin], depth: int) -> Origin:
        """Walks a function of this file with its arguments' rows; returns its result's rows."""
        if depth >= MAX_HELPER_DEPTH:
            return UNKNOWN
        helper = self.helpers[call.func.id]
        parameters = self._bound_parameters(helper, call, names, depth)
        key = (helper.name, frozenset(parameters.items()), depth)
        if key not in self.returns:
            self.returns[key] = UNKNOWN
            scope = {**self.module_names, **parameters}
            self.returns[key] = self._block(helper.body, scope, depth + 1)
        return self.returns[key]

    def _bound_parameters(
        self, helper: ast.FunctionDef, call: ast.Call, names: dict[str, Origin], depth: int
    ) -> dict[str, Origin]:
        bound = dict.fromkeys(_parameter_names(helper), UNKNOWN)
        positional = [*helper.args.posonlyargs, *helper.args.args]
        for parameter, value in zip(positional, call.args, strict=False):
            bound[parameter.arg] = self._origin(value, names, depth)
        for keyword in call.keywords:
            if keyword.arg in bound:
                bound[keyword.arg] = self._origin(keyword.value, names, depth)
        return bound


def _argument_sources(tree: ast.Module, flags: dict[str, str]) -> dict[str, Source]:
    """argparse ``dest`` -> rows, for the flags of the command that carry a placeholder."""
    declared = _declared_dests(tree)
    return {
        declared.get(flag, _default_dest([flag])): Source(role, f"argument {flag}")
        for flag, role in flags.items()
    }


def _declared_dests(tree: ast.Module) -> dict[str, str]:
    """Option string -> ``dest`` of every ``add_argument`` call with option strings."""
    dests = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _callee_name(node.func) == "add_argument"):
            continue
        options = [
            arg.value for arg in node.args if _text(arg) is not None and arg.value.startswith("-")
        ]
        if not options:
            continue
        dest = _text(_argument(node, None, "dest")) or _default_dest(options)
        dests.update(dict.fromkeys(options, dest))
    return dests


def _default_dest(options: list[str]) -> str:
    """argparse's rule: the first long option, else the first one, as an identifier."""
    chosen = next((option for option in options if option.startswith("--")), options[0])
    return chosen.lstrip("-").replace("-", "_")


def _parts(statement: ast.stmt) -> tuple[list[ast.AST], list[list[ast.stmt]]]:
    """A statement's own expressions, and the blocks of statements nested in it."""
    headers: list[ast.AST] = []
    blocks: list[list[ast.stmt]] = []
    for _, value in ast.iter_fields(statement):
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, ast.excepthandler | ast.match_case):
                blocks.append(item.body)
            elif isinstance(item, ast.AST) and not isinstance(item, ast.stmt):
                headers.append(item)
        if items and isinstance(items[0], ast.stmt):
            blocks.append(items)
    return headers, blocks


def _parameter_names(helper: ast.FunctionDef) -> Iterator[str]:
    arguments = helper.args
    yield from (arg.arg for arg in (*arguments.posonlyargs, *arguments.args))
    yield from (arg.arg for arg in arguments.kwonlyargs)
    yield from (arg.arg for arg in (arguments.vararg, arguments.kwarg) if arg)


def _environment_item(node: ast.Subscript) -> Source | None:
    """``os.environ["SKEPTIC_EVAL"]`` and the like."""
    return _environment_source(_text(node.slice)) if _is_environ(node.value) else None


def _environment_call(call: ast.Call) -> Source | None:
    """``os.environ.get("SKEPTIC_EVAL")`` or ``os.getenv("SKEPTIC_EVAL")``."""
    func = call.func
    reads_environ = isinstance(func, ast.Attribute) and (
        func.attr == "get" and _is_environ(func.value)
    )
    if not reads_environ and _callee_name(func) != "getenv":
        return None
    return _environment_source(_text(_argument(call, 0, "key")))


def _environment_source(variable: str | None) -> Source | None:
    role = ENVIRONMENT_ROLES.get(variable or "")
    return Source(role, variable) if role else None


def _is_environ(node: ast.expr) -> bool:
    return _callee_name(node) == "environ"


def _is_argv(node: ast.expr) -> bool:
    return _callee_name(node) == "argv"


def _is_numpy(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id in NUMPY_NAMES


def _callee_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _argument(call: ast.Call, position: int | None, keyword: str) -> ast.expr | None:
    for item in call.keywords:
        if item.arg == keyword:
            return item.value
    if position is not None and position < len(call.args):
        return call.args[position]
    return None


def _text(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _axis_position(statistic: str) -> int:
    return 1 if statistic in QUANTILES else 0


def _across_rows(call: ast.Call, axis_position: int) -> bool:
    """True unless the call names an axis other than the rows (``axis=1``: within each row)."""
    axis = _argument(call, axis_position, "axis")
    if axis is None:
        return True
    return isinstance(axis, ast.Constant) and axis.value in ACROSS_ROWS


def _same_length(target: ast.Tuple | ast.List, value: ast.expr) -> bool:
    return isinstance(value, ast.Tuple | ast.List) and len(value.elts) == len(target.elts)


def _evidence(call: ast.Call, learned_from: Origin) -> str:
    shown = ast.unparse(call.func)
    if len(shown) > MAX_SHOWN_CALL:
        shown = f".{call.func.attr}"
    roles = {source.role for source in learned_from}
    rows = (
        "training and predicted rows together"
        if roles == {TRAIN, EVAL}
        else "the rows it is asked to predict"
    )
    via = " and ".join(sorted({source.via for source in learned_from}))
    return (
        f"`{shown}(...)` at line {call.lineno} learns from {rows}, read through {via}; "
        "its effect on the score was not measured"
    )
