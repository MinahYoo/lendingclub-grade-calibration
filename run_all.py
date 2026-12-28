"""scripts/의 분석을 폴더와 파일 번호 순서대로 실행한다.

python run_all.py                    전체
python run_all.py 04_threshold       한 단계만
python run_all.py 08_paper/03        한 스크립트만
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    paths = sorted((ROOT / "scripts").glob("*/*.py"))
    jobs = [p for p in paths if p.relative_to(ROOT / "scripts").as_posix().startswith(prefix)]
    if not jobs:
        sys.exit(f"해당하는 스크립트가 없다: {prefix}")
    for path in jobs:
        print(f"[{path.relative_to(ROOT / 'scripts')}]", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
