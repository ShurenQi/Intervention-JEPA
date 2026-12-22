"""Verify package layering, import targets, and absence of dependency cycles."""

import argparse
import ast
import importlib.util
import json
from pathlib import Path


def project_root():
    return Path(__file__).resolve().parents[2]


def _dependency_cycles(graph):
    visited, active, route = set(), set(), []
    cycles = set()

    def visit(module):
        visited.add(module)
        active.add(module)
        route.append(module)
        for dependency in sorted(graph[module]):
            if dependency not in graph:
                continue
            if dependency in active:
                cycles.add(tuple(sorted(route[route.index(dependency) :])))
            elif dependency not in visited:
                visit(dependency)
        route.pop()
        active.remove(module)

    for module in sorted(graph):
        if module not in visited:
            visit(module)
    return [list(cycle) for cycle in sorted(cycles)]


def _module_symbols(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(
                    item.id for item in ast.walk(target) if isinstance(item, ast.Name)
                )
    return names


def structure(root):
    """Statically verify layered imports, symbols, and acyclicity under src/."""
    root = Path(root)
    errors = []
    graph = {}
    symbols, requested = {}, []
    count = 0
    for path in (root / "src").rglob("*.py"):
        count += 1
        relative = path.relative_to(root).as_posix()
        own_parts = path.relative_to(root / "src").with_suffix("").parts
        if own_parts[-1] == "__init__":
            own_parts = own_parts[:-1]
        own_module = ".".join(own_parts)
        dependencies = graph.setdefault(own_module, set())
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=relative)
            symbols[own_module] = _module_symbols(tree)
        except SyntaxError as error:
            errors.append({"path": relative, "error": str(error)})
            continue
        package = (
            own_module if path.name == "__init__.py" else own_module.rpartition(".")[0]
        )
        for node in ast.walk(tree):
            names = (
                [item.name for item in node.names]
                if isinstance(node, ast.Import)
                else (
                    [
                        (
                            importlib.util.resolve_name(
                                "." * node.level + (node.module or ""), package
                            )
                            if node.level
                            else node.module or ""
                        )
                    ]
                    if isinstance(node, ast.ImportFrom)
                    else []
                )
            )
            for name in names:
                if name == own_module and path.name != "__init__.py":
                    errors.append(
                        {"path": relative, "line": node.lineno, "self_import": name}
                    )
                if name == "src" or name.startswith("src."):
                    errors.append(
                        {
                            "path": relative,
                            "line": node.lineno,
                            "invalid_import_root": name,
                        }
                    )
                layer = own_parts[1] if len(own_parts) > 1 else ""
                dependency = name.split(".")[1] if name.startswith("worldrep.") else ""
                forbidden = (
                    layer == "common"
                    and dependency not in ("", "common")
                    or layer in ("methods", "models", "data")
                    and dependency in ("experiments", "reporting")
                    or layer == "reporting"
                    and dependency in ("methods", "models", "data", "experiments")
                )
                if forbidden:
                    errors.append(
                        {
                            "path": relative,
                            "line": node.lineno,
                            "reverse_dependency": name,
                        }
                    )
                if name.startswith("worldrep."):
                    target = root / "src" / Path(*name.split("."))
                    if (
                        not target.with_suffix(".py").is_file()
                        and not (target / "__init__.py").is_file()
                    ):
                        errors.append(
                            {
                                "path": relative,
                                "line": node.lineno,
                                "missing_module": name,
                            }
                        )
                    dependencies.add(name)
                    if isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            child = target / alias.name
                            if child.with_suffix(".py").is_file() or (
                                child / "__init__.py"
                            ).is_file():
                                dependencies.add(name + "." + alias.name)
                            elif "vendor" not in own_parts and alias.name != "*":
                                requested.append((relative, node.lineno, name, alias.name))
    for path, line, module, symbol in requested:
        if module in symbols and symbol not in symbols[module]:
            errors.append(
                {
                    "path": path,
                    "line": line,
                    "module": module,
                    "missing_symbol": symbol,
                }
            )
    first_party = {name: edges for name, edges in graph.items() if ".vendor" not in name}
    cycles = _dependency_cycles(first_party)
    errors.extend({"dependency_cycle": cycle} for cycle in cycles)
    return {"passed": not errors, "python_modules": count, "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project_root())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = structure(args.root)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if not report["passed"]:
        raise SystemExit(1)
    return 0
