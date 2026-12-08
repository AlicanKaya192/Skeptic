"""Where in the code a model learns from the rows it is asked to predict (SL1).

The probe in ``leakage`` shows that predictions depend on the other rows to predict, but
not where. This check reads the candidate's Python files without running them and names
the line where ``.fit(...)``, ``.fit_transform(...)`` or a statistic across rows
(``.mean()``, ``.median()``, ``np.std(...)`` and the like) is taken over the rows to
predict, or over training and predicted rows put together. Its effect on the score is not
measured, so the finding is a warning.

A statistic whose value is thrown away (a statement of its own, such as
``rows['x'].mean()``) or only shown (an argument of ``print``, ``display`` or a logging
call such as ``logger.info``, f-strings included) reaches no prediction and is not a
finding. A fit always is, since it changes the object it is called on.

Rows are traced from where the code reads them:

- the environment: ``os.environ[...]``, ``os.environ.get(...)``, ``os.getenv(...)`` of
  ``SKEPTIC_TRAIN`` or ``SKEPTIC_EVAL``;
- argparse: ``args.<dest>`` of a flag that carries ``{train}`` or ``{eval}`` in
  ``run.command``, with ``dest`` taken from ``add_argument`` or derived from the flag;
- ``sys.argv[i]``, where ``i`` is the placeholder's position after the script in
  ``run.command``;

and on through readers (``pd.read_csv``, ``pd.read_parquet`` and the like), assignments,
column selection, ``.values``, ``.to_numpy()``, ``.drop()``, ``.copy()``, ``.fillna()``,
``.astype()``. ``pd.concat``, ``np.concatenate`` and ``np.vstack`` of training and predicted
rows mix them.

Each function of the file is read once per call depth, with its parameters and the
module-level names it uses left open; a call fills them in with what they hold at that
call. Read on its own, a function knows only the rows it reads itself.

Limits, so a silent result is no proof of honesty:

- Only the same file is read. Data read in another module, methods and ``self.x``,
  ``async def`` bodies, dynamic code and paths built from pieces are not followed.
- Functions of the same file are followed at most two calls deep. A function that is
  never called, or called only in ways not followed (a callback, ``df.apply(f)``), is
  read on its own: only the rows it reads itself count.
- Names bound by ``for``, ``with ... as`` and comprehensions are taken to hold unknown
  rows, even when an outer name is the same, so this leak:
  ``for frame in [rows]: fit(frame)`` is not found.
- Arithmetic (``rows - mean``) and positional argparse arguments do not carry where rows
  came from; branches are read in order, as if each of them ran.
- A statistic with an axis that is not a constant is taken as one within each row, and
  so is one whose first argument is not the axis, such as ``Series.mode(True)``.
- A file nested too deeply to follow is skipped with a note.
"""

import ast
from collections.abc import Iterator
from dataclasses import dataclass, field

from skeptic.detectors.base import AuditContext, Finding, python_trees
from skeptic.detectors.leakage import DETECTOR
from skeptic.runner.base import PLACEHOLDER, PLACEHOLDERS, RunnerError, parse_command

TRAIN, EVAL = "train", "eval"
# Open ends of a function read on its own: filled in at each call.
PARAMETER, MODULE_NAME = "parameter", "module name"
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
# Calls that turn a path into rows: Skeptic hands over CSV files, but a candidate may still
# read a Parquet copy of them.
READERS = frozenset({"read_csv", "read_table", "read_parquet", "loadtxt", "genfromtxt"})
COMBINERS = frozenset({"concat", "concatenate", "vstack"})
KEEPING_METHODS = frozenset({"to_numpy", "drop", "copy", "fillna", "astype"})
KEEPING_ATTRIBUTES = frozenset({"values", "loc", "iloc", "T"})
ACROSS_ROWS = (None, 0, "index", "rows")
# A statistic only passed to these is shown, not used for a prediction.
OUTPUT_FUNCTIONS = frozenset({"print", "display", "pprint"})
LOGGING_METHODS = frozenset(
    {"debug", "info", "warning", "warn", "error", "critical", "exception", "log"}
)
MAX_HELPER_DEPTH = 2
# Stands for code the evidence does not quote, so candidate text never reaches the report.
UNSHOWN = "(...)"


@dataclass(frozen=True)
class Source:
    """Rows of one role (train or eval) and how the code got hold of them."""

    role: str
    via: str


Origin = frozenset[Source]
UNKNOWN: Origin = frozenset()
# A fit or statistic inside a function, with rows that are known only at a call.
Pending = tuple[ast.Call, Origin]


@dataclass(frozen=True)
class CommandRoles:
    """Which flags and ``sys.argv`` positions of ``run.command`` carry train or eval rows."""

    flags: dict[str, str] = field(default_factory=dict)
    positions: dict[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Summary:
    """What a function returns and fits on, in terms of its open ends."""

    returned: Origin = UNKNOWN
    pending: frozenset[Pending] = frozenset()


@dataclass
class _Scope:
    names: dict[str, Origin]
    # None at module level; in a function, the fits waiting for a call to name their rows.
    pending: set[Pending] | None = None

    def lookup(self, name: str) -> Origin:
        if name in self.names:
            return self.names[name]
        return self.module_name(name)

    def module_name(self, name: str) -> Origin:
        """What a module-level name holds as seen from here: known only at module level."""
        if self.pending is None:
            return self.names.get(name, UNKNOWN)
        return frozenset({Source(MODULE_NAME, name)})


class StaticLeakageDetector:
    name = "static_leakage"

    def check(self, context: AuditContext) -> list[Finding]:
        return fit_on_eval_rows(context.sources, context.command)


def fit_on_eval_rows(sources: dict[str, str], command: str | None) -> list[Finding]:
    """Lines that fit or take a statistic over the rows to predict, one finding per line."""
    roles = command_roles(command)
    findings = []
    for path, tree in python_trees(sources):
        try:
            findings += _FileTracer(path, tree, roles).findings()
        except RecursionError:
            findings.append(_skipped(path))
    return findings


def _skipped(path: str) -> Finding:
    return Finding(
        code="leakage.static_check_skipped",
        detector=DETECTOR,
        severity="info",
        evidence=(
            "the file nests its code too deeply to follow, so it was not checked for fits "
            "on the rows to predict"
        ),
        location=path,
    )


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
        self.summaries: dict[tuple[str, int], _Summary] = {}
        self.located: dict[int, Finding] = {}

    def findings(self) -> list[Finding]:
        self._block(self.tree.body, _Scope({}), depth=0)
        # Each function on its own too, so code that reads its rows inside main() is seen.
        for helper in self.helpers.values():
            self._summary(helper, depth=0)
        return [self.located[line] for line in sorted(self.located)]

    def _block(self, statements: list[ast.stmt], scope: _Scope, depth: int) -> Origin:
        """Walks statements in order; returns where the rows of any ``return`` came from."""
        returned = UNKNOWN
        for statement in statements:
            if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            headers, blocks = _parts(statement)
            unused = _unused_values(statement, headers)
            for header in headers:
                self._check_calls(header, scope, depth, unused)
            if isinstance(statement, ast.Return):
                returned |= self._origin(statement.value, scope, depth)
            self._bind(statement, scope, depth)
            for block in blocks:
                returned |= self._block(block, scope, depth)
        return returned

    def _check_calls(self, node: ast.AST, scope: _Scope, depth: int, unused: set[ast.Call]) -> None:
        """Checks every call in ``node``; a statistic in ``unused`` reaches no prediction."""
        scope = _without_comprehension_names(node, scope)
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            if call not in unused or _is_fit(call):
                self._learned(call, self._fitted_rows(call, scope, depth), scope)
            if self._is_helper_call(call):
                self._call_helper(call, scope, depth)

    def _fitted_rows(self, call: ast.Call, scope: _Scope, depth: int) -> Origin:
        """Rows a fit or a statistic across rows learns from; nothing for other calls."""
        func = call.func
        if not isinstance(func, ast.Attribute):
            return UNKNOWN
        if func.attr in FITS:
            return self._origin(_argument(call, 0, "X"), scope, depth)
        if _is_numpy(func.value):
            if func.attr in NUMPY_STATISTICS and _across_rows(call, _axis_position(func.attr) + 1):
                return self._origin(_argument(call, 0, "a"), scope, depth)
            return UNKNOWN
        if func.attr in STATISTICS and _across_rows(call, _axis_position(func.attr)):
            return self._origin(func.value, scope, depth)
        return UNKNOWN

    def _learned(self, call: ast.Call, learned_from: Origin, scope: _Scope) -> None:
        """Locates a fit on known predicted rows; one on open ends waits for the call."""
        known = frozenset(source for source in learned_from if source.role in (TRAIN, EVAL))
        if any(source.role == EVAL for source in known):
            self._locate(call, known)
        if scope.pending is not None and known != learned_from:
            scope.pending.add((call, learned_from))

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

    def _bind(self, statement: ast.stmt, scope: _Scope, depth: int) -> None:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                self._assign(target, statement.value, scope, depth)
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            self._assign(statement.target, statement.value, scope, depth)
        elif isinstance(statement, ast.For | ast.AsyncFor):
            scope.names.update(dict.fromkeys(_stored_names(statement.target), UNKNOWN))
        elif isinstance(statement, ast.With | ast.AsyncWith):
            for item in statement.items:
                scope.names.update(dict.fromkeys(_stored_names(item.optional_vars), UNKNOWN))

    def _assign(self, target: ast.expr, value: ast.expr, scope: _Scope, depth: int) -> None:
        if isinstance(target, ast.Name):
            scope.names[target.id] = self._origin(value, scope, depth)
        elif isinstance(target, ast.Tuple | ast.List):
            pairs = _same_length(target, value)
            for index, element in enumerate(target.elts):
                if pairs:
                    self._assign(element, value.elts[index], scope, depth)
                elif isinstance(element, ast.Name):
                    scope.names[element.id] = UNKNOWN

    def _origin(self, node: ast.expr | None, scope: _Scope, depth: int) -> Origin:
        """Which training or predicted rows an expression holds, as far as it can be told."""
        # A loop, not recursion: a chain like rows.copy().copy()... can be thousands long.
        while node is not None:
            source = self._read_source(node)
            if source:
                return frozenset({source})
            inner = _row_keeping_inner(node)
            if inner is None:
                break
            node = inner
        if isinstance(node, ast.Name):
            return scope.lookup(node.id)
        if isinstance(node, ast.Call):
            return self._call_origin(node, scope, depth)
        if isinstance(node, ast.List | ast.Tuple):
            return frozenset().union(*(self._origin(item, scope, depth) for item in node.elts))
        return UNKNOWN

    def _read_source(self, node: ast.expr) -> Source | None:
        """The rows an expression reads directly: an environment variable, argument or argv."""
        if isinstance(node, ast.Subscript):
            return _environment_item(node) or self._argv_item(node)
        if isinstance(node, ast.Attribute):
            return self.arguments.get(node.attr)
        if isinstance(node, ast.Call):
            return _environment_call(node)
        return None

    def _call_origin(self, call: ast.Call, scope: _Scope, depth: int) -> Origin:
        callee = _callee_name(call.func)
        if callee in READERS:
            return self._origin(_argument(call, 0, "filepath_or_buffer"), scope, depth)
        if callee in COMBINERS:
            return self._origin(_argument(call, 0, "objs"), scope, depth)
        if self._is_helper_call(call):
            return self._call_helper(call, scope, depth)
        return UNKNOWN

    def _argv_item(self, node: ast.Subscript) -> Source | None:
        index = node.slice
        if not _is_argv(node.value) or not isinstance(index, ast.Constant):
            return None
        return self.positions.get(index.value)

    def _is_helper_call(self, call: ast.Call) -> bool:
        return isinstance(call.func, ast.Name) and call.func.id in self.helpers

    def _call_helper(self, call: ast.Call, scope: _Scope, depth: int) -> Origin:
        """Fills a function's open ends with this call's rows; returns its result's rows."""
        if depth >= MAX_HELPER_DEPTH:
            return UNKNOWN
        helper = self.helpers[call.func.id]
        summary = self._summary(helper, depth + 1)
        arguments = self._bound_parameters(helper, call, scope, depth)
        for fit, learned_from in summary.pending:
            self._learned(fit, _filled(learned_from, arguments, scope), scope)
        return _filled(summary.returned, arguments, scope)

    def _summary(self, helper: ast.FunctionDef, depth: int) -> _Summary:
        """Reads a function once per depth, its parameters and module names left open."""
        key = (helper.name, depth)
        if key not in self.summaries:
            # Stands in while the function is read, so recursion ends.
            self.summaries[key] = _Summary()
            parameters = {
                name: frozenset({Source(PARAMETER, name)}) for name in _parameter_names(helper)
            }
            scope = _Scope(parameters, pending=set())
            returned = self._block(helper.body, scope, depth)
            self.summaries[key] = _Summary(returned, frozenset(scope.pending))
        return self.summaries[key]

    def _bound_parameters(
        self, helper: ast.FunctionDef, call: ast.Call, scope: _Scope, depth: int
    ) -> dict[str, Origin]:
        bound = dict.fromkeys(_parameter_names(helper), UNKNOWN)
        positional = [*helper.args.posonlyargs, *helper.args.args]
        for parameter, value in zip(positional, call.args, strict=False):
            bound[parameter.arg] = self._origin(value, scope, depth)
        for keyword in call.keywords:
            if keyword.arg in bound:
                bound[keyword.arg] = self._origin(keyword.value, scope, depth)
        return bound


def _unused_values(statement: ast.stmt, headers: list[ast.AST]) -> set[ast.Call]:
    """Calls whose value is thrown away or only shown, so a statistic there changes nothing."""
    unused = set(_receivers(statement.value)) if isinstance(statement, ast.Expr) else set()
    for header in headers:
        for node in ast.walk(header):
            if isinstance(node, ast.Call) and _is_output(node.func):
                shown = [*node.args, *(keyword.value for keyword in node.keywords)]
                unused.update(
                    inner
                    for item in shown
                    for inner in ast.walk(item)
                    if isinstance(inner, ast.Call)
                )
    return unused


def _receivers(node: ast.expr) -> Iterator[ast.Call]:
    """The calls a thrown-away chain such as ``rows.mean().round(2)`` is built on."""
    while isinstance(node, ast.Call | ast.Attribute | ast.Subscript):
        if isinstance(node, ast.Call):
            yield node
            node = node.func
        node = node.value if isinstance(node, ast.Attribute | ast.Subscript) else None


def _is_output(func: ast.expr) -> bool:
    """``print(...)``, ``display(...)`` or a logging call such as ``logger.info(...)``."""
    if isinstance(func, ast.Name):
        return func.id in OUTPUT_FUNCTIONS
    return isinstance(func, ast.Attribute) and func.attr in LOGGING_METHODS


def _is_fit(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr in FITS


def _without_comprehension_names(node: ast.AST, scope: _Scope) -> _Scope:
    """The scope with every name a comprehension in ``node`` binds taken as unknown rows."""
    bound = {
        name
        for comprehension in ast.walk(node)
        if isinstance(comprehension, ast.comprehension)
        for name in _stored_names(comprehension.target)
    }
    if not bound:
        return scope
    # The pending set is shared, so fits found here still wait for the function's call.
    return _Scope({**scope.names, **dict.fromkeys(bound, UNKNOWN)}, scope.pending)


def _stored_names(target: ast.expr | None) -> Iterator[str]:
    """Names a ``for``, ``with ... as`` or comprehension target binds."""
    if target is None:
        return
    for node in ast.walk(target):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id


def _filled(origin: Origin, arguments: dict[str, Origin], caller: _Scope) -> Origin:
    """A function's open ends replaced by what they hold at one call."""
    filled: set[Source] = set()
    for source in origin:
        if source.role == PARAMETER:
            filled |= arguments.get(source.via, UNKNOWN)
        elif source.role == MODULE_NAME:
            filled |= caller.module_name(source.via)
        else:
            filled.add(source)
    return frozenset(filled)


def _row_keeping_inner(node: ast.expr) -> ast.expr | None:
    """The expression whose rows ``node`` keeps: ``x[...]``, ``x.values``, ``x.copy()``."""
    if isinstance(node, ast.Subscript | ast.Starred):
        return node.value
    if isinstance(node, ast.Attribute) and node.attr in KEEPING_ATTRIBUTES:
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in KEEPING_METHODS
    ):
        return node.func.value
    return None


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
    roles = {source.role for source in learned_from}
    rows = (
        "training and predicted rows together"
        if roles == {TRAIN, EVAL}
        else "the rows it is asked to predict"
    )
    via = " and ".join(sorted({source.via for source in learned_from}))
    return (
        f"`{_shown_call(call.func)}(...)` at line {call.lineno} learns from {rows}, "
        f"read through {via}; its effect on the score was not measured"
    )


def _shown_call(func: ast.Attribute) -> str:
    """The called method in a few names only: no strings or other text from the code."""
    return f"{_shown_owner(func.value)}.{func.attr}"


def _shown_owner(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        arguments = "..." if node.args or node.keywords else ""
        return f"{_shown_name(node.func)}({arguments})"
    if isinstance(node, ast.Subscript):
        return f"{_shown_name(node.value)}[...]"
    return _shown_name(node)


def _shown_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = node.value.id if isinstance(node.value, ast.Name) else UNSHOWN
        return f"{owner}.{node.attr}"
    return UNSHOWN
