import ast
import importlib.util
import pathlib
import sys

source = pathlib.Path("report.py").read_text()
spec = importlib.util.spec_from_file_location("report", "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

got = report.render([("a", "1.50"), ("b c", 7), ("d", "12.5")])
want = '{"report": [3 rows]}\n"a":\t$1.50\n"b c":\t7\n"d":\t12.5\n--------\n'
assert got == want, f"render returned {got!r}"
assert report.render([]) == '{"report": [0 rows]}\n--------\n'
assert report.slug("Hello, World!") == "hello-world"
assert report.total([("a", 2), ("b", 3)]) == 5

def functions(text):
    return {n.name: ast.dump(n) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}


now = functions(source)
before = functions(pathlib.Path(sys.argv[1]).read_text())
assert sorted(now) == ["render", "slug", "total"], sorted(now)
assert now["slug"] == before["slug"], "slug was changed"
assert now["total"] == before["total"], "total was changed"
assert "NotImplementedError" not in source
print("check ok")
