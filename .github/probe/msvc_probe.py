# Temporary (fix/msvc only, removed before merge): compile chosen test and demo files with MSVC, /c only, every file
# to the end, and print every error and warning, so one run shows the whole list.
import concurrent.futures, os, re, subprocess, sys
files = [f for f in open(sys.argv[1]).read().split() if f]
flags = ["/nologo", "/c", "/std:c++20", "/O2", "/DNDEBUG", "/EHsc", "/MD", "/W4", "/WX", "/permissive-", "/utf-8",
         "/Zc:preprocessor", "/bigobj", "/wd4459", "/wd4702", "/wd4834", "/D_CRT_SECURE_NO_WARNINGS",
         '/DSNICHOLLS_CORE_FIXTURE_DIR="tests/fixtures"', "/Iinclude", "/Itests",
         "/Ithird_party/googletest/googletest/include", "/Ithird_party/googletest/googlemock/include",
         "/Ithird_party/benchmark/include", "/Fonul"]
def one(f):
    p = subprocess.run(["cl", *flags, f], capture_output=True, text=True, errors="replace")
    return f, p.returncode, p.stdout + p.stderr
bad = 0
with concurrent.futures.ThreadPoolExecutor(4) as ex:
    for f, rc, out in ex.map(one, files):
        lines = [l for l in out.splitlines() if re.search(r"(error|warning) C\d+|^\s{4,}\S", l) and not l.strip().endswith(".cpp")]
        print(f"== {'ok  ' if rc == 0 else 'FAIL'} {f}")
        if rc:
            bad += 1
            for l in lines[:60]:
                print("   ", l.replace(os.getcwd() + "\\", "")[:400])
print(f"{bad} of {len(files)} files failed")
