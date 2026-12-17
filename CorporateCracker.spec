# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH)
portrait = root / "src" / "addis" / "capri.png"

a = Analysis(
    [str(root / "src" / "desktop" / "overlay.py")],
    pathex=[str(root)],
    binaries=collect_dynamic_libs("ctranslate2"),
    datas=[(str(portrait), "prjpictures")] + collect_data_files("faster_whisper"),
    hiddenimports=["keyboard"],
    excludes=["torch", "ollama"],
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="CorporateCracker-Live",
    icon=str(portrait),
    console=False,
)
