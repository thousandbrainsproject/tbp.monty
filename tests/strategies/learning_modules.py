# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from hypothesis import strategies as st


@st.composite
def learning_module_id(draw: st.DrawFn) -> str:
    return draw(st.text())
