"""Import-time guarantee: the package imports without deepspeed installed.

The PR removes the hard dependency on deepspeed. The paths touched by this
branch (gpt_dataset, blendable_dataset, data_samplers, parallel_state,
utils) must import cleanly with no deepspeed distribution present. The one
exception is realm_dataset_utils, which imports deepspeed at module level
and is out of scope for this change.
"""

import subprocess
import sys
import textwrap


def test_core_modules_import_without_deepspeed():
    code = textwrap.dedent("""
        import sys
        import blendcorpus.utils
        import blendcorpus.parallel_state
        import blendcorpus.data.gpt_dataset
        import blendcorpus.data.blendable_dataset
        import blendcorpus.data.data_samplers
        assert "deepspeed" not in sys.modules, "deepspeed was imported"
        print("ok")
    """)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
