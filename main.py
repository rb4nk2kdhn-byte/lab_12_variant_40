from __future__ import annotations

import json
import multiprocessing
import re
import sys
from dataclasses import dataclass
from functools import wraps
from multiprocessing.queues import Queue
from pathlib import Path
from queue import Empty
from typing import Any, Callable, TypeVar, cast


_PATH_PATTERN = re.compile(r"[A-Za-z0-9]+(?:/[A-Za-z0-9]+)*\Z")
_SIZE_PATTERN = re.compile(r"[0-9]{1,4}\Z")

F = TypeVar("F", bound=Callable[..., Any])


def count_validation_calls(function: F) -> F: #рахує виклики перевірки та зберігає її результати винятки й метадані

    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        wrapper.call_count += 1
        metadata = {
            "function": function.__name__,
            "call_number": wrapper.call_count,
            "arguments": {
                "section": args[0] if len(args) > 0 else kwargs.get("section"),
                "line": args[1] if len(args) > 1 else kwargs.get("line"),
            },
        }

        try:
            result = function(*args, **kwargs)
        except Exception as error:
            wrapper.results.append(None)
            wrapper.exceptions.append(error)
            wrapper.metadata.append(metadata)
            wrapper.history.append(
                {"metadata": metadata, "result": None, "exception": error}
            )
            raise
        else:
            wrapper.results.append(result)
            wrapper.exceptions.append(None)
            wrapper.metadata.append(metadata)
            wrapper.history.append(
                {"metadata": metadata, "result": result, "exception": None}
            )
            return result

    wrapper.call_count = 0
    wrapper.results = []
    wrapper.exceptions = []
    wrapper.metadata = []
    wrapper.history = []
    return cast(F, wrapper)


@count_validation_calls
def _validate_record(section: str, line: str) -> tuple[Any, ...]: #перевіряє один рядок запису та вертає кортеж його полів 

    if section == "directories":
        if len(line) < 1 or len(line) > 80 or _PATH_PATTERN.fullmatch(line) is None:
            raise ValueError("Некоректний шлях папки")
        return (line,)

    if section == "entries":
        if line.count("|") != 1:
            raise ValueError("Запис файла повинен містити один роздільник '|'")

        path, raw_size = line.split("|")
        if len(path) < 1 or len(path) > 80 or _PATH_PATTERN.fullmatch(path) is None:
            raise ValueError("Некоректний шлях файла")
        if _SIZE_PATTERN.fullmatch(raw_size) is None:
            raise ValueError("Некоректний розмір файла")

        size = int(raw_size)
        if not 0 <= size <= 9999:
            raise ValueError("Розмір файла поза допустимим діапазоном")
        return (path, size)

    raise ValueError("Невідомий розділ")


def _reset_validation_statistics() -> None:
    _validate_record.call_count = 0
    _validate_record.results.clear()
    _validate_record.exceptions.clear()
    _validate_record.metadata.clear()
    _validate_record.history.clear()


def _validation_statistics() -> tuple[int, int, int]:
    calls = _validate_record.call_count
    rejected = sum(error is not None for error in _validate_record.exceptions)
    accepted = calls - rejected
    return accepted, rejected, calls


@dataclass(frozen=True)
class DirectoryRecord: #запис про явно задану папку архіву

    path: str


@dataclass(frozen=True)
class FileRecord: #запис про файл архіву

    path: str
    size: int


class ArchiveTree: #модель дерева папок і файлів архіву

    def __init__(
        self,
        directories: list[tuple[str, ...]],
        entries: list[tuple[str, int]],
    ) -> None:
        self.directories: list[DirectoryRecord] = [
            DirectoryRecord(path=record[0]) for record in directories
        ]
        self.entries: list[FileRecord] = [
            FileRecord(path=record[0], size=record[1]) for record in entries
        ]

    def _build_statistics(
        self,
    ) -> tuple[
        list[str],
        dict[str, int],
        dict[str, int],
        dict[str, int],
        dict[str, int],
        int,
    ]:
        #повторний повний шлях файла враховується лише один раз
        # значенням лишається розмір першого запису з цим шляхом
        unique_files: dict[str, FileRecord] = {}
        for record in self.entries:
            if record.path not in unique_files:
                unique_files[record.path] = record

        folders: set[str] = set()

        def add_folder_and_ancestors(path: str) -> None:
            current = path
            while current:
                folders.add(current)
                if "/" not in current:
                    break
                current = current.rsplit("/", 1)[0]

        for record in self.directories:
            add_folder_and_ancestors(record.path)

        for record in unique_files.values():
            parent = record.path.rpartition("/")[0]
            if parent:
                add_folder_and_ancestors(parent)

        folder_paths = sorted(folders)
        direct_counts = {path: 0 for path in folder_paths}
        direct_sizes = {path: 0 for path in folder_paths}

        #файли без / належать кореню архіву а не окремій папці
        for record in unique_files.values():
            parent = record.path.rpartition("/")[0]
            if parent:
                direct_counts[parent] += 1
                direct_sizes[parent] += record.size

        subtree_counts = direct_counts.copy()
        subtree_sizes = direct_sizes.copy()

        #накопичує статистику знизу вгору по дереву папок шоб врахувати всі підпапки
        deepest_first = sorted(
            folder_paths,
            key=lambda path: path.count("/"),
            reverse=True,
        )
        for path in deepest_first:
            parent = path.rpartition("/")[0]
            if parent:
                subtree_counts[parent] += subtree_counts[path]
                subtree_sizes[parent] += subtree_sizes[path]

        total_archive_size = sum(record.size for record in unique_files.values())

        return (
            folder_paths,
            direct_counts,
            direct_sizes,
            subtree_counts,
            subtree_sizes,
            total_archive_size,
        )

    def aggregate_folders(self) -> list[str]: #повертає підсумки за папками та перелік порожніх папок

        (
            folder_paths,
            _,
            _,
            subtree_counts,
            subtree_sizes,
            _,
        ) = self._build_statistics()

        result = [
            f"Папка: {path} {subtree_counts[path]} {subtree_sizes[path]}"
            for path in folder_paths
        ]

        empty_paths = [path for path in folder_paths if subtree_counts[path] == 0]
        result.append("Порожні: " + (" ".join(empty_paths) if empty_paths else "-"))
        return result

    def plan_archive_cleanup(self) -> list[str]:#аовертає підсумки за папками та визначає найменший достатній кандидат 

        (
            folder_paths,
            direct_counts,
            direct_sizes,
            _,
            subtree_sizes,
            total_archive_size,
        ) = self._build_statistics()

        result = [
            (
                f"Саме в папці: {path} {direct_counts[path]} "
                f"{direct_sizes[path]} {subtree_sizes[path] - direct_sizes[path]}"
            )
            for path in folder_paths
        ]

        candidate: tuple[int, str] | None = None
        if total_archive_size > 0:
            candidates = [
                (subtree_sizes[path], path)
                for path in folder_paths
                if subtree_sizes[path] * 2 >= total_archive_size
            ]
            if candidates:
                candidate = min(candidates)

        if candidate is None:
            result.append("Кандидат очищення: -")
        else:
            size, path = candidate
            result.append(f"Кандидат очищення: {path} {size}")

        return result


def read_archive_tree(source: str) -> ArchiveTree: #повторює повний текст введення на модель архіву 

    _reset_validation_statistics()

    directories: list[tuple[str, ...]] = []
    entries: list[tuple[str, int]] = []
    current_section: str | None = None

    for line in source.splitlines():
        if line == "":
            continue

        if line == "[directories]":
            current_section = "directories"
            continue
        if line == "[entries]":
            current_section = "entries"
            continue

        if current_section is None:
            continue

        try:
            record = _validate_record(current_section, line)
        except ValueError:
            #неправильний запис пропускається обробка продовжується
            continue

        if current_section == "directories":
            directories.append((record[0],))
        else:
            entries.append((record[0], record[1]))

    return ArchiveTree(directories, entries)


def _save_snapshot(tree: ArchiveTree, filename: str = "records.json") -> None: #записує прийняті записи у json зберігаючи їхній початковий порядок

    snapshot = {
        "directories": [[record.path] for record in tree.directories],
        "entries": [[record.path, record.size] for record in tree.entries],
    }
    Path(filename).write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_snapshot(filename: str = "records.json") -> ArchiveTree: #зчитує json знімок і відновлює модель архіву

    snapshot = json.loads(Path(filename).read_text(encoding="utf-8"))
    directories = [(record[0],) for record in snapshot["directories"]]
    entries = [(record[0], record[1]) for record in snapshot["entries"]]
    return ArchiveTree(directories, entries)


def _archive_worker(
    task: str,
    directories: list[tuple[str, ...]],
    entries: list[tuple[str, int]],
    result_queue: Queue,
) -> None:

    try:
        tree = ArchiveTree(directories, entries)
        if task == "aggregate":
            result = tree.aggregate_folders()
        elif task == "cleanup":
            result = tree.plan_archive_cleanup()
        else:
            raise ValueError("Невідоме завдання робочого процесу")
        result_queue.put((task, True, result))
    except Exception as error:
        result_queue.put((task, False, f"{type(error).__name__}: {error}"))


def _run_in_two_processes(tree: ArchiveTree) -> tuple[list[str], list[str]]: #запускає два незалежні обчислення у двох окремих процесаз 

    directories = [(record.path,) for record in tree.directories]
    entries = [(record.path, record.size) for record in tree.entries]

    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_archive_worker,
            args=("aggregate", directories, entries, result_queue),
        ),
        context.Process(
            target=_archive_worker,
            args=("cleanup", directories, entries, result_queue),
        ),
    ]

    results: dict[str, list[str]] = {}
    try:
        for process in processes:
            process.start()

        for _ in processes:
            try:
                task, successful, payload = result_queue.get(timeout=30)
            except Empty as error:
                raise RuntimeError("Робочий процес не повернув результат") from error

            if not successful:
                raise RuntimeError(f"Помилка робочого процесу: {payload}")
            results[task] = payload

        for process in processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join()
                raise RuntimeError("Робочий процес не завершився")
            if process.exitcode != 0:
                raise RuntimeError("Робочий процес завершився з помилкою")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
        result_queue.close()
        result_queue.join_thread()

    return results["aggregate"], results["cleanup"]


def main() -> None:
    source = sys.stdin.read()
    parsed_tree = read_archive_tree(source)

    accepted, rejected, checks = _validation_statistics()

    # зберігаємо прийняті записи, а обчислення виконуємо вже зі знімка
    _save_snapshot(parsed_tree)
    archive = _load_snapshot()

    # Спочатку запускаємо обидві частини послідовно
    sequential_aggregate = archive.aggregate_folders()
    sequential_cleanup = archive.plan_archive_cleanup()

    #потім ті самі незалежні частини запускаємо у двох процесах
    parallel_aggregate, parallel_cleanup = _run_in_two_processes(archive)

    #перевірка збігу
    if (
        sequential_aggregate != parallel_aggregate
        or sequential_cleanup != parallel_cleanup
    ):
        raise RuntimeError("Послідовні та паралельні результати не збігаються")

    print(f"Прийнято: {accepted}")
    print(f"Відхилено: {rejected}")
    print(f"Перевірок: {checks}")

    for line in sequential_aggregate:
        print(line)
    for line in sequential_cleanup:
        print(line)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
