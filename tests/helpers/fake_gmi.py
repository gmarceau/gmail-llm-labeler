"""A stub gmi (lieer) that records its calls, first on plumbum's PATH.

'label' runs gmi sync and gmi push. The conftest puts this stub in place for
every test, so no test can run the real gmi against real mail.
"""

from pathlib import Path
from typing import List


class FakeGmi:
    def __init__(self, bin_dir: Path) -> None:
        self.bin_dir = bin_dir
        self.calls_file = bin_dir / "gmi-calls.txt"
        bin_dir.mkdir(parents=True, exist_ok=True)
        script = bin_dir / "gmi"
        # Exits with the code in gmi-<command>.exit when that file exists.
        script.write_text(
            "#!/bin/sh\n"
            f'echo "$*" >> "{self.calls_file}"\n'
            f'f="{bin_dir}/gmi-$1.exit"\n'
            '[ -f "$f" ] && exit "$(cat "$f")"\n'
            "exit 0\n"
        )
        script.chmod(0o755)

    def fail(self, command: str, code: int) -> None:
        """Make 'gmi <command>' exit with code."""
        (self.bin_dir / f"gmi-{command}.exit").write_text(f"{code}\n")

    def calls(self) -> List[str]:
        """Each call's arguments, e.g. 'sync -C /path/to/repo'."""
        if not self.calls_file.exists():
            return []
        return self.calls_file.read_text().splitlines()

    def commands(self) -> List[str]:
        """Each call's gmi command: ['sync', 'push']."""
        return [call.split()[0] for call in self.calls()]
