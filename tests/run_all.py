"""Все наборы тестов: каждый идёт отдельным процессом, несколько сразу.

  python tests/run_all.py                    все
  python tests/run_all.py test_model         только названные
  python tests/run_all.py -j 2               по два сразу, если компьютеру тяжело (обычно по три)

Код завершения 0 значит, что прошли все. Зависший набор через 10 минут останавливается и пишет, где стоит каждый поток.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_S = 600
# Самые долгие идут первыми, иначе в конце все ждут одного
LONG = ("test_hollow", "test_support_rebuild", "test_common_and_2d", "test_layers", "test_engine", "test_prepare_repair_analysis", "test_shell_smoke")
START = "import faulthandler, runpy, sys; faulthandler.dump_traceback_later(float(sys.argv[1]), exit=True); sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name='__main__')"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Прогнать наборы тестов")
    ap.add_argument("names", nargs="*", help="имена наборов, например test_model; без них идут все")
    ap.add_argument("-j", type=int, default=3, help="сколько наборов идёт одновременно")
    args = ap.parse_args()

    found = {p.stem: p for p in sorted((ROOT / "tests").glob("*/test_*.py"))}
    unknown = [n for n in args.names if n not in found]
    if unknown:
        print("Нет таких наборов:", ", ".join(unknown), "| есть:", ", ".join(found))
        return 2
    todo = sorted(args.names or found, key=lambda n: LONG.index(n) if n in LONG else len(LONG))
    total, failed, lock, start = len(todo), [], threading.Lock(), time.time()
    logs = Path(tempfile.mkdtemp(prefix="slicer_tests_"))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}

    def work() -> None:
        while True:
            with lock:
                if not todo:
                    return
                name = todo.pop(0)
            t, log = time.time(), logs / f"{name}.log"
            with open(log, "wb") as out:
                code = subprocess.run([sys.executable, "-c", START, str(LIMIT_S), str(found[name])], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
            with lock:
                print(f"{'СБОЙ' if code else ' ок '} {name} · {time.time() - t:.0f} с", flush=True)
                if code:
                    failed.append(name)
                    print("     ", "\n      ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]), flush=True)

    crew = [threading.Thread(target=work) for _ in range(max(1, args.j))]
    for t in crew:
        t.start()
    for t in crew:
        t.join()
    print(f"прошло {total - len(failed)} из {total} за {time.time() - start:.0f} с, журналы: {logs}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
