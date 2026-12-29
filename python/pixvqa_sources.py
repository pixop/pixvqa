"""Files needed from the pinned upstream revisions by the portable frame worker."""

from hashlib import sha256
from pathlib import Path

CVQA = {
    "NR/NR_model.py": "260667a4a362ec60f5624eb82e2070969101d7431c66e6f9fff1c9349a75bd86",
    "NR/VQA_NR.py": "4d8e9ff2d653c4e35751f6185996724fe3ada8e072c44a15dd6217f6b2a18fa9",
}
SIMPLEVQA = {
    "test_demo.py": "ed09d19ba224094900cad9a09dedba27c0a7c847c01f4f9d4271465a91b4ff4b",
    "model/UGC_BVQA_model.py": "dc13a07c3c55a5e57cc0b524fda9b548f2b24ca8462ee1a7dce94d405ae5b486",
}
CHIPQA = {
    "hdr_chipqa.py": "34758fb44242edf291b7170d2db9a2922cd9fae079869326fcfb7232a6edf307",
    "utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "utils/colour_utils.py": "060177b482ed63359137c84f842fe33c7ae09bb8a16a3202bd0384880b18ef6a",
    "utils/hdr_utils.py": "f9ce543220744d35bd71cab33dff7dbd2f9a9ee2bf99455a638b244d40523a59",
    "ChipQA/ChipQA_tmp/niqe.py": "e1913aa9b7795d4f1f9f313fd081e0d2ad639152a94c389dc0c70a357fa9e288",
    "ChipQA/ChipQA_tmp/save_stats.py": "7e56a91a4c855b441f6960fb7256b14c2330b48050b4bdd87eb45d76ed09bd11",
    "ChipQA/ChipQA_tmp/frames_modelparameters.mat": "61e7d9e318e50cef94df041ab0b0efe7db12ae6fa5184ff4ba33590f083406ba",
}


def verified_export(root: Path, commit: str, files: dict, assets: set[str]) -> bool:
    """Distinguish a verified source export from a development Git checkout."""
    marker = root / ".pixvqa-revision"
    if not marker.is_file():
        return False

    # These directories go on sys.path. Reject additional importable files,
    # including bytecode, rather than trusting a revision stamp alone.
    allowed = set(files) | assets | {marker.name}
    for path in root.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and path.relative_to(root).as_posix() not in allowed):
            raise ValueError(f"Unexpected file in PixVQA model directory: {path}")
    if marker.read_text(encoding="ascii").strip() != commit:
        raise ValueError(f"Wrong model revision in {root}")
    for name, expected in files.items():
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unverified model source: {root / name}")
    return True
