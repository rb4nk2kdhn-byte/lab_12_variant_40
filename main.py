from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Callable, ParamSpec, TypeVar, cast


DirectoryRow = tuple[str]
EntryRow = tuple[str, int]
ParsedRecord = DirectoryRow | EntryRow
P = ParamSpec("P")
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class DirectoryRecord:
    path: str


@dataclass(frozen=True, slots=True)
class FileRecord:
    path: str
    size: int


@dataclass(frozen=True, slots=True)
class FolderSummary:
    path: str
    files: int
    size: int
    direct_files: int
    direct_size: int
    subfolder_size: int


@dataclass(frozen=True, slots=True)
class ValidationEvent:
    result: ParsedRecord | None
    exception: Exception | None
    metadata: dict[str, str]


VALIDATION_CALLS = 0
VALIDATION_EVENTS: list[ValidationEvent] = []

PATH_PATTERN = re.compile(r"[A-Za-z0-9]+(?:/[A-Za-z0-9]+)*\Z")
INTEGER_PATTERN = re.compile(r"[0-9]{1,4}\Z")
MAX_RECORDS_PER_SECTION = 48


def track_validation(function: Callable[P, T]) -> Callable[P, T]:
    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        global VALIDATION_CALLS
        VALIDATION_CALLS += 1

        section = str(args[0]) if args else str(kwargs.get("section", ""))
        raw_record = str(args[1]) if len(args) > 1 else str(
            kwargs.get("raw_record", "")
        )
        record_number = args[2] if len(args) > 2 else kwargs.get(
            "record_number", 1
        )
        metadata = {
            "module": function.__module__,
            "name": function.__name__,
            "qualname": function.__qualname__,
            "section": section,
            "record_number": str(record_number),
            "raw_record": raw_record,
            "call_number": str(VALIDATION_CALLS),
        }

        try:
            result = function(*args, **kwargs)
        except Exception as error:
            VALIDATION_EVENTS.append(
                ValidationEvent(
                    result=None,
                    exception=error,
                    metadata=metadata,
                )
            )
            raise

        VALIDATION_EVENTS.append(
            ValidationEvent(
                result=result,
                exception=None,
                metadata=metadata,
            )
        )
        return result

    return wrapper


@track_validation
def _validate_record(
    section: str,
    raw_record: str,
    record_number: int = 1,
) -> ParsedRecord:
    if record_number > MAX_RECORDS_PER_SECTION:
        raise ValueError("Перевищено кількість записів у розділі")

    if section == "directories":
        if len(raw_record) > 80 or PATH_PATTERN.fullmatch(raw_record) is None:
            raise ValueError("Некоректний шлях папки")
        return (raw_record,)

    if section == "entries":
        fields = raw_record.split("|")
        if len(fields) != 2:
            raise ValueError("Некоректна кількість полів запису файла")

        path, size_text = fields
        if len(path) > 80 or PATH_PATTERN.fullmatch(path) is None:
            raise ValueError("Некоректний шлях файла")
        if INTEGER_PATTERN.fullmatch(size_text) is None:
            raise ValueError("Некоректний розмір файла")
        return path, int(size_text)

    raise ValueError("Невідомий розділ")


class ArchiveTree:
    def __init__(
        self, directories: list[DirectoryRow], entries: list[EntryRow]
    ) -> None:
        self.directories: list[DirectoryRecord] = [
            DirectoryRecord(path) for (path,) in directories
        ]
        self.entries: list[FileRecord] = [
            FileRecord(path, size) for path, size in entries
        ]

    @staticmethod
    def _parent_path(path: str) -> str:
        return path.rpartition("/")[0]

    @staticmethod
    def _add_folder_and_ancestors(path: str, folders: set[str]) -> None:
        current_path = ""
        for part in path.split("/"):
            current_path = part if not current_path else f"{current_path}/{part}"
            folders.add(current_path)

    def _build_summaries(self) -> tuple[list[FolderSummary], int]:
        folders: set[str] = set()

        for directory in self.directories:
            self._add_folder_and_ancestors(directory.path, folders)

        for file_record in self.entries:
            parent = self._parent_path(file_record.path)
            if parent:
                self._add_folder_and_ancestors(parent, folders)

        unique_files: dict[str, int] = {}
        for file_record in self.entries:
            if file_record.path not in unique_files:
                unique_files[file_record.path] = file_record.size

        archive_size = sum(unique_files.values())
        direct_counts = {path: 0 for path in folders}
        direct_sizes = {path: 0 for path in folders}

        for file_path, size in unique_files.items():
            parent = self._parent_path(file_path)
            if parent in direct_counts:
                direct_counts[parent] += 1
                direct_sizes[parent] += size

        children = {path: [] for path in folders}
        for path in folders:
            parent = self._parent_path(path)
            if parent in children:
                children[parent].append(path)

        total_files: dict[str, int] = {}
        total_sizes: dict[str, int] = {}
        summaries_by_path: dict[str, FolderSummary] = {}

        deepest_first = sorted(
            folders,
            key=lambda path: (path.count("/"), path),
            reverse=True,
        )

        for path in deepest_first:
            subfolder_files = sum(total_files[child] for child in children[path])
            subfolder_size = sum(total_sizes[child] for child in children[path])
            direct_file_count = direct_counts[path]
            direct_file_size = direct_sizes[path]

            total_files[path] = direct_file_count + subfolder_files
            total_sizes[path] = direct_file_size + subfolder_size
            summaries_by_path[path] = FolderSummary(
                path=path,
                files=total_files[path],
                size=total_sizes[path],
                direct_files=direct_file_count,
                direct_size=direct_file_size,
                subfolder_size=subfolder_size,
            )

        summaries = [summaries_by_path[path] for path in sorted(folders)]
        return summaries, archive_size

    def aggregate_folders(self) -> list[str]:
        summaries, _ = self._build_summaries()
        lines = [
            f"Папка: {item.path} {item.files} {item.size}"
            for item in summaries
        ]

        empty_folders = [item.path for item in summaries if item.files == 0]
        lines.append(f"Порожні: {' '.join(empty_folders) if empty_folders else '-'}")
        return lines

    def plan_archive_cleanup(self) -> list[str]:
        summaries, archive_size = self._build_summaries()
        lines = [
            f"Саме в папці: {item.path} {item.direct_files} "
            f"{item.direct_size} {item.subfolder_size}"
            for item in summaries
        ]

        candidates = [
            item
            for item in summaries
            if archive_size > 0 and item.size * 2 >= archive_size
        ]

        if candidates:
            best = min(candidates, key=lambda item: (item.size, item.path))
            lines.append(f"Кандидат очищення: {best.path} {best.size}")
        else:
            lines.append("Кандидат очищення: -")

        return lines


def read_archive_tree(source: str) -> ArchiveTree:
    global VALIDATION_CALLS
    VALIDATION_CALLS = 0
    VALIDATION_EVENTS.clear()

    directories: list[DirectoryRow] = []
    entries: list[EntryRow] = []
    section_counts = {"directories": 0, "entries": 0}
    current_section: str | None = None

    for line in source.splitlines():
        if line == "[directories]":
            current_section = "directories"
            continue
        if line == "[entries]":
            current_section = "entries"
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = None
            continue
        if not line or current_section is None:
            continue

        section_counts[current_section] += 1
        try:
            record = _validate_record(
                current_section,
                line,
                section_counts[current_section],
            )
        except ValueError:
            continue

        if current_section == "directories":
            directories.append(cast(DirectoryRow, record))
        else:
            entries.append(cast(EntryRow, record))

    return ArchiveTree(directories, entries)


def _save_and_reload(tree: ArchiveTree) -> ArchiveTree:
    snapshot = {
        "directories": [
            {"path": record.path} for record in tree.directories
        ],
        "entries": [
            {"path": record.path, "bytes": record.size}
            for record in tree.entries
        ],
    }

    snapshot_path = Path("records.json")
    snapshot_path.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    loaded = json.loads(snapshot_path.read_text(encoding="utf-8"))

    loaded_directories: list[DirectoryRow] = [
        (item["path"],) for item in loaded["directories"]
    ]
    loaded_entries: list[EntryRow] = [
        (item["path"], item["bytes"]) for item in loaded["entries"]
    ]
    return ArchiveTree(loaded_directories, loaded_entries)


def _worker_aggregate(
    directories: list[DirectoryRow], entries: list[EntryRow]
) -> list[str]:
    return ArchiveTree(directories, entries).aggregate_folders()


def _worker_cleanup(
    directories: list[DirectoryRow], entries: list[EntryRow]
) -> list[str]:
    return ArchiveTree(directories, entries).plan_archive_cleanup()


def main() -> None:
    source = sys.stdin.read()
    parsed_tree = read_archive_tree(source)

    checks = VALIDATION_CALLS
    accepted = len(parsed_tree.directories) + len(parsed_tree.entries)
    rejected = checks - accepted

    tree = _save_and_reload(parsed_tree)

    sequential_primary = tree.aggregate_folders()
    sequential_extra = tree.plan_archive_cleanup()

    directories_snapshot = [
        (record.path,) for record in tree.directories
    ]
    entries_snapshot = [
        (record.path, record.size) for record in tree.entries
    ]

    with ProcessPoolExecutor(max_workers=2) as executor:
        primary_future = executor.submit(
            _worker_aggregate,
            directories_snapshot,
            entries_snapshot,
        )
        extra_future = executor.submit(
            _worker_cleanup,
            directories_snapshot,
            entries_snapshot,
        )
        parallel_primary = primary_future.result()
        parallel_extra = extra_future.result()

    if (
        sequential_primary != parallel_primary
        or sequential_extra != parallel_extra
    ):
        raise RuntimeError("Послідовні та паралельні результати не збігаються")

    output_lines = [
        f"Прийнято: {accepted}",
        f"Відхилено: {rejected}",
        f"Перевірок: {checks}",
        *sequential_primary,
        *sequential_extra,
    ]
    sys.stdout.write("\n".join(output_lines) + "\n")


if __name__ == "__main__":
    main()
