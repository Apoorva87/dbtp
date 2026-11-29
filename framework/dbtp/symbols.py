# SPDX-License-Identifier: MIT
from urllib.parse import quote

def vscode(location):
    return f"vscode://file/{quote(location['file'].lstrip('/'), safe='/')}:{location['line']}" if location else ""
