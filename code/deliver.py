"""Compile and verify the report, then build the course ZIP from an allowlist."""
import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf

from data import ROOT


def deliver(engine):
    source = ROOT / "report"
    template = (source/"template.tex").read_text(encoding="utf-8")
    logs = ROOT / "runs" / "report-build"
    logs.mkdir(parents=True, exist_ok=True)
    build = logs / "build"
    build.mkdir(parents=True, exist_ok=True)
    output = logs / "report.pdf"
    command = [engine, "-interaction=nonstopmode", "-halt-on-error",
               f"-output-directory={logs}", "report.tex"]
    for compact in (False, True):
        from report import generate
        generate(compact=compact)
        filled = (source/"report.tex").read_text(encoding="utf-8")
        if filled.partition(r"\begin{document}")[0] != template.partition(r"\begin{document}")[0]:
            raise ValueError("Template preamble changed")
        headings = r"\\(?:section|subsection)\{[^{}]+\}"
        if re.findall(headings, filled) != re.findall(headings, template):
            raise ValueError("Template chapter or subsection order changed")
        # The template keeps Fandol and TeX Gyre font names. On this Windows
        # machine fontconfig lookup for those names can block, so compile a
        # build copy that points at the same font files supplied by their paths.
        main = r"\setmainfont{TeX Gyre Termes}"
        if main not in filled or "fontset=fandol" not in filled:
            raise ValueError("Template font declarations changed")
        user_fonts = Path.home() / "AppData/Local/Microsoft/Windows/Fonts"
        font_roots = [ROOT / "runs" / "texfonts", user_fonts, Path("C:/Windows/Fonts")]
        fdir = next((candidate for candidate in font_roots
                     if (candidate / "fandol" / "fandol" / "FandolSong-Regular.otf").exists()
                     or (candidate / "FandolSong-Regular.otf").exists()), None)
        tdir = next((candidate for candidate in font_roots
                     if (candidate / "tex-gyre" / "tex-gyre" / "opentype" / "texgyretermes-regular.otf").exists()
                     or (candidate / "texgyretermes-regular.otf").exists()), None)
        if fdir is not None and tdir is not None:
            fdir = (fdir / "fandol" / "fandol") if (fdir / "fandol").exists() else fdir
            tdir = (tdir / "tex-gyre" / "tex-gyre" / "opentype") if (tdir / "tex-gyre").exists() else tdir
            fdir, tdir = fdir.as_posix(), tdir.as_posix()
            definitions = "\n".join([
                rf"\setmainfont[Path={tdir}/,Extension=.otf,UprightFont=texgyretermes-regular,BoldFont=texgyretermes-bold,ItalicFont=texgyretermes-italic,BoldItalicFont=texgyretermes-bolditalic]{{TeXGyreTermes}}",
                rf"\setCJKmainfont[Path={fdir}/,Extension=.otf,UprightFont=FandolSong-Regular,BoldFont=FandolSong-Bold,ItalicFont=FandolKai-Regular,BoldItalicFont=FandolSong-Bold]{{FandolSong-Regular}}",
                rf"\setCJKsansfont[Path={fdir}/,Extension=.otf,UprightFont=FandolHei-Regular,BoldFont=FandolHei-Bold]{{FandolHei-Regular}}",
                rf"\setCJKmonofont[Path={fdir}/,Extension=.otf,UprightFont=FandolFang-Regular]{{FandolFang-Regular}}",
                rf"\setCJKfamilyfont{{zhsong}}[Path={fdir}/,Extension=.otf,UprightFont=FandolSong-Regular,BoldFont=FandolSong-Bold]{{FandolSong-Regular}}",
                rf"\setCJKfamilyfont{{zhhei}}[Path={fdir}/,Extension=.otf,UprightFont=FandolHei-Regular,BoldFont=FandolHei-Bold]{{FandolHei-Regular}}",
                rf"\setCJKfamilyfont{{zhkai}}[Path={fdir}/,Extension=.otf,UprightFont=FandolKai-Regular]{{FandolKai-Regular}}",
                rf"\setCJKfamilyfont{{zhfs}}[Path={fdir}/,Extension=.otf,UprightFont=FandolFang-Regular]{{FandolFang-Regular}}",
                r"\providecommand\heiti{\CJKfamily{zhhei}}",
                r"\providecommand\songti{\CJKfamily{zhsong}}",
                r"\providecommand\kaishu{\CJKfamily{zhkai}}",
                r"\providecommand\fangsong{\CJKfamily{zhfs}}",
            ])
            build_source = filled.replace("fontset=fandol", "fontset=none").replace(main, definitions)
        else:
            build_source = filled
        (build / "report.tex").write_text(build_source, encoding="utf-8")
        for name in ("training.pdf", "attention.pdf"):
            if (source / name).exists():
                shutil.copyfile(source / name, build / name)
        for _ in range(2):
            with (logs / "compile.txt").open("wb") as log:
                subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT,
                               check=True, env=os.environ.copy())
        with pymupdf.open(output) as check:
            if len(check) <= 5:
                break
    with pymupdf.open(output) as pdf:
        pages = len(pdf)
        if not 1 <= pages <= 5:
            raise ValueError(f"Unexpected page count: {pages}")
        text = re.sub(r"\s+", "", "".join(p.get_text() for p in pdf))
        for required in ("颜欣然", "10224804401", "实验结果与分析", "BERTScore"):
            if required not in text:
                raise ValueError(f"PDF text is missing {required}")
        for i, page in enumerate(pdf, 1):
            page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25)).save(logs/f"page-{i}.png")
    latex_log = (logs / "report.log").read_text(encoding="utf-8", errors="replace")
    for issue in (r"LaTeX Warning: There were undefined references", r"Missing character:"):
        if issue in latex_log:
            raise ValueError(issue)
    if any(float(size) >= 5 for size in re.findall(r"Overfull \\[hv]box \(([\d.]+)pt", latex_log)):
        raise ValueError("Inspect report.log for material overflow before packaging")
    (ROOT / "report.pdf").write_bytes(output.read_bytes())
    files = [ROOT / name for name in ("report.pdf", "requirements.txt", "README.md", "自评.md")
             if (ROOT / name).exists()]
    files.extend(sorted((ROOT / "code").glob("*.py")))
    files.extend(source / name for name in ("template.tex", "report.tex", "training.pdf", "attention.pdf")
                 if (source / name).exists())
    archive = ROOT / "10224804401_颜欣然_Seq2Seq.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert sorted(bundle.namelist()) == sorted(p.relative_to(ROOT).as_posix() for p in files)
    print(f"Built {archive.name}, report has {pages} pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="xelatex")
    args = parser.parse_args()
    deliver(args.engine)
