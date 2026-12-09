* Fixed the Windows CLI passing quoted arguments to ``.bat`` launchers, such as ``python.bat -c "import sys"``,
  with escaped quotes that ``cmd.exe`` split into several arguments.
