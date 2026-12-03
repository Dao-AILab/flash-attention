"""CPU tests for ``tools/sass_diff.py``.

The tool says which *instructions* changed between two disassemblies of the same
kernel. nvdisasm prints branch targets as absolute code addresses, so a kernel that
grows by one instruction retargets every later branch: the exact diff then reports the
tail as rewritten, and ``--ignore-branch-targets`` is what compares the control flow
without the layout.
"""

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "sass_diff.py"


def _load_sass_diff():
    spec = importlib.util.spec_from_file_location("sass_diff", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sass_diff = _load_sass_diff()

# B inserts one FADD at 0x30. Both conditional branches keep jumping to the instruction
# they jumped to, but those instructions move along with the rest of the tail, from 0x60
# to 0x70 and from 0x90 to 0xa0.
DUMP_A = """\
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
        /*0010*/                   ISETP.GE.AND P0, PT, R0, 0x20, PT ;
        /*0020*/               @P0 BRA 0x60 ;
        /*0030*/                   FADD R2, R2, R3 ;
        /*0040*/                   FFMA R4, R2, R3, R4 ;
        /*0050*/                   ISETP.LE.AND P1, PT, R4, 0x10, PT ;
        /*0060*/                   FADD R6, R1, R2 ;
        /*0070*/               @P1 BRA 0x90 ;
        /*0080*/                   EXIT ;
        /*0090*/                   EXIT ;
"""

DUMP_B = """\
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
        /*0010*/                   ISETP.GE.AND P0, PT, R0, 0x20, PT ;
        /*0020*/               @P0 BRA 0x70 ;
        /*0030*/                   FADD R9, R2, R3 ;
        /*0040*/                   FADD R2, R2, R3 ;
        /*0050*/                   FFMA R4, R2, R3, R4 ;
        /*0060*/                   ISETP.LE.AND P1, PT, R4, 0x10, PT ;
        /*0070*/                   FADD R6, R1, R2 ;
        /*0080*/               @P1 BRA 0xa0 ;
        /*0090*/                   EXIT ;
        /*00a0*/                   EXIT ;
"""


def _parse(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return sass_diff.parse_sass(str(path))


def _regions(blocks):
    return [
        (block.tag, len(block.a_lines), len(block.b_lines))
        for block in blocks
        if block.tag != "equal"
    ]


def _diff(tmp_path, a, b, ignore_branch_targets=False):
    a_lines, b_lines = _parse(tmp_path, "a.sass", a), _parse(tmp_path, "b.sass", b)
    if ignore_branch_targets:
        sass_diff.mask_branch_targets(a_lines)
        sass_diff.mask_branch_targets(b_lines)
    return sass_diff.diff_sass(a_lines, b_lines)


def test_exact_diff_reports_every_retargeted_branch(tmp_path):
    # Both branch lines differ (0x60 -> 0x70, 0x90 -> 0xa0) even though neither branch
    # moves; the first region also holds the inserted FADD.
    assert _regions(_diff(tmp_path, DUMP_A, DUMP_B)) == [("replace", 1, 2), ("replace", 1, 1)]


def test_ignore_branch_targets_reports_only_the_inserted_instruction(tmp_path):
    regions = _regions(_diff(tmp_path, DUMP_A, DUMP_B, ignore_branch_targets=True))
    assert regions == [("insert", 0, 1)]


def test_ignore_branch_targets_hides_a_moved_branch(tmp_path):
    # The flag compares control flow without its targets, so a branch that really moves
    # is invisible: this is what "ignore" means, and the exact diff still shows it.
    other = DUMP_A.replace("BRA 0x60", "BRA 0x70")
    assert _regions(_diff(tmp_path, DUMP_A, other)) == [("replace", 1, 1)]
    assert _regions(_diff(tmp_path, DUMP_A, other, ignore_branch_targets=True)) == []


def test_immediate_matching_a_code_address_is_kept(tmp_path):
    # 0x40 is the address of an instruction in this dump, but it is an operand here.
    dump = (
        "        /*0000*/                   IADD3 R0, R0, 0x40, RZ ;\n"
        "        /*0010*/                   EXIT ;\n"
        "        /*0020*/                   NOP ;\n"
        "        /*0030*/                   NOP ;\n"
        "        /*0040*/                   EXIT ;\n"
    )
    lines = _parse(tmp_path, "a.sass", dump)
    sass_diff.mask_branch_targets(lines)
    assert lines[0].normalized == "IADD3 R_0, R_0, 0x40, RZ"


def test_label_targets_are_untouched(tmp_path):
    # nvdisasm -g style: the branch already names a label, which carries no address.
    # Labels sit in column zero, instructions stay indented.
    dump = (
        "        /*0000*/                   ISETP.GE.AND P0, PT, R0, 0x20, PT ;\n"
        ".L_x_0:\n"
        "        /*0010*/               @P0 BRA .L_x_0 ;\n"
        "        /*0020*/                   EXIT ;\n"
    )
    lines = _parse(tmp_path, "a.sass", dump)
    sass_diff.mask_branch_targets(lines)
    assert lines[2].normalized == "@P_0 BRA .L_x_0"
