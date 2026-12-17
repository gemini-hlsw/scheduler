# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from contextlib import contextmanager
from io import BytesIO, StringIO
from pathlib import Path
from typing import Iterator, Optional, TextIO, TypeAlias, Union

from definitions import ROOT_DIR

__all__ = [
    'DataSource',
    'FileBasedService',
]

# Where a service reads a file from: the name of a file in its data folder, or an uploaded file.
DataSource: TypeAlias = Union[str, BytesIO]


class FileBasedService:
    """
    A service whose data comes from files, the resource and environment services among them.

    Each file is a DataSource: the name of a file shipped in the service's data folder for its
    mode (``scheduler/services/<service>/data/<subdir>``), or an uploaded file. The service
    sets ``_subdir`` to that folder.
    """

    _subdir: Path

    @staticmethod
    def data_dir(service: str) -> Path:
        """The data folder of a service package, e.g. ``data_dir('resource')``."""
        return Path(ROOT_DIR) / 'scheduler' / 'services' / service / 'data'

    @staticmethod
    def _describe_source(source: DataSource, folder: Optional[Path] = None) -> str:
        """How a source is named in the logs and errors."""
        if isinstance(source, str):
            return str((folder if folder is not None else Path()) / source)
        return getattr(source, 'name', None) or 'uploaded file'

    @contextmanager
    def _open_text(self, source: DataSource, folder: Optional[Path] = None) -> Iterator[TextIO]:
        """
        Open a source as text.

        Args:
            source (DataSource): a file name, looked up in ``folder``, or an uploaded file.
            folder (Optional[Path]): where a file name is looked up. Defaults to ``_subdir``.

        Raises:
            FileNotFoundError: a named file is not there.
        """
        if isinstance(source, str):
            with open((folder if folder is not None else self._subdir) / source, 'r') as f:
                yield f
        else:
            yield StringIO(source.getvalue().decode())
