"""
Smoke-call render functions for a representative cross-section of modules.
Streamlit is replaced by a no-op mock that swallows all calls but never returns
truthy from button-like widgets, so the render fn returns early before doing
network I/O — we just verify the *pre-button* code path doesn't crash.
"""
from __future__ import annotations

import importlib
import sys
import traceback
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ─── Streamlit mock ──────────────────────────────────────────────────────────
class _Container:
    def __init__(self, *_a, **_k): pass
    def __enter__(self): return self
    def __exit__(self, *_a): return False
    def __iter__(self):
        for _ in range(8): yield self
    def __getattr__(self, _n):
        return _no_op


def _no_op(*_a, **_k):
    # Buttons/checkboxes/multiselect must return falsy/empty
    return False


def _first_options(args, kwargs):
    """Pull options from positional[1] or kwargs['options']; default safe stub."""
    opt = kwargs.get("options")
    if opt is None and len(args) >= 2:
        opt = args[1]
    if opt is None:
        return ["__opt__"]
    try:
        if hasattr(opt, "__iter__"):
            seq = list(opt)
            return seq if seq else ["__opt__"]
    except Exception:
        pass
    return ["__opt__"]


def _selectbox(*a, **k):
    return _first_options(a, k)[0]


def _radio(*a, **k):
    return _first_options(a, k)[0]


def _slider(label="", min_value=0, max_value=10, value=None, *_a, **_k):
    if value is not None:
        return value if not isinstance(value, (list, tuple)) else value[0]
    return min_value


def _number_input(label="", min_value=0.0, max_value=1.0, value=0.0, *_a, **_k):
    return value if value is not None else min_value


def _text_input(label="", value="", *_a, **_k):
    return value if value is not None else ""


def _multiselect(*a, **k):
    default = k.get("default")
    if default is None and len(a) >= 3:
        default = a[2]
    if default is None:
        return [_first_options(a, k)[0]]
    return list(default) if hasattr(default, "__iter__") else [default]


def _expander(*_a, **_k):
    return _Container()


def _container(*_a, **_k):
    return _Container()


def _columns(spec, *_a, **_k):
    n = spec if isinstance(spec, int) else len(spec)
    return [_Container() for _ in range(max(1, n))]


def _tabs(labels, *_a, **_k):
    return [_Container() for _ in labels]


def _markdown(*_a, **_k): return None
def _write(*_a, **_k): return None
def _info(*_a, **_k): return None
def _warning(*_a, **_k): return None
def _error(*_a, **_k): return None
def _success(*_a, **_k): return None
def _caption(*_a, **_k): return None
def _title(*_a, **_k): return None
def _header(*_a, **_k): return None
def _subheader(*_a, **_k): return None
def _spinner(*_a, **_k): return _Container()
def _empty(*_a, **_k): return _Container()
def _stop(*_a, **_k):
    raise _StopRender()


class _StopRender(Exception):
    pass


def _cache_data(*dargs, **dkwargs):
    """Pass-through decorator (no caching since no streamlit runtime)."""
    if dargs and callable(dargs[0]):
        return dargs[0]
    def deco(fn): return fn
    return deco


class _SessionState(dict):
    def __getattr__(self, k): return self.get(k)
    def __setattr__(self, k, v): self[k] = v


def install_streamlit_mock() -> types.ModuleType:
    st = types.ModuleType("streamlit")
    # widgets
    def _falsy(*a, **k): return False
    st.button = _falsy
    st.checkbox = _falsy
    st.toggle = _falsy
    st.selectbox = _selectbox
    st.select_slider = _selectbox
    st.slider = _slider
    st.number_input = _number_input
    st.text_input = _text_input
    st.text_area = _text_input
    st.multiselect = _multiselect
    st.radio = _radio
    import datetime as _dt_mod
    def _date_in(*a, **k):
        v = k.get("value")
        if v is None and len(a) >= 2:
            v = a[1]
        if isinstance(v, _dt_mod.date):
            return v
        if isinstance(v, (tuple, list)) and v and isinstance(v[0], _dt_mod.date):
            return tuple(v)
        return _dt_mod.date.today()
    def _time_in(*a, **k):
        return _dt_mod.time(12, 0)
    st.date_input = _date_in
    st.time_input = _time_in
    # column_config sub-namespace
    class _ColCfg:
        @staticmethod
        def TextColumn(*a, **k): return None
        @staticmethod
        def NumberColumn(*a, **k): return None
        @staticmethod
        def DateColumn(*a, **k): return None
        @staticmethod
        def CheckboxColumn(*a, **k): return None
        @staticmethod
        def SelectboxColumn(*a, **k): return None
        @staticmethod
        def LinkColumn(*a, **k): return None
        @staticmethod
        def ImageColumn(*a, **k): return None
        @staticmethod
        def ProgressColumn(*a, **k): return None
        @staticmethod
        def BarChartColumn(*a, **k): return None
        @staticmethod
        def LineChartColumn(*a, **k): return None
    st.column_config = _ColCfg()
    st.color_picker = _text_input
    st.file_uploader = _no_op
    st.download_button = _no_op
    st.form_submit_button = _no_op
    # layout
    st.columns = _columns
    st.tabs = _tabs
    st.expander = _expander
    st.container = _container
    st.empty = _empty
    st.sidebar = _Container()
    st.form = _expander
    # outputs
    st.markdown = _markdown
    st.write = _write
    st.text = _markdown
    st.code = _markdown
    st.json = _markdown
    st.info = _info
    st.warning = _warning
    st.error = _error
    st.success = _success
    st.caption = _caption
    st.title = _title
    st.header = _header
    st.subheader = _subheader
    st.divider = _no_op
    st.image = _no_op
    st.dataframe = _no_op
    st.table = _no_op
    st.metric = _no_op
    st.plotly_chart = _no_op
    st.pyplot = _no_op
    st.altair_chart = _no_op
    st.bar_chart = _no_op
    st.line_chart = _no_op
    st.area_chart = _no_op
    st.map = _no_op
    st.audio = _no_op
    st.video = _no_op
    st.balloons = _no_op
    st.snow = _no_op
    st.toast = _no_op
    st.progress = _Container
    st.spinner = _spinner
    st.status = _spinner
    st.popover = _expander
    st.dialog = _expander
    # state / config
    st.session_state = _SessionState()
    st.set_page_config = _no_op
    st.cache_data = _cache_data
    st.cache_resource = _cache_data
    st.experimental_memo = _cache_data
    st.experimental_singleton = _cache_data
    st.rerun = _no_op
    st.experimental_rerun = _no_op
    st.stop = _stop
    # placeholder for st.runtime / st.components etc.
    st.runtime = types.SimpleNamespace(
        exists=lambda: False, get_instance=lambda: None
    )
    components = types.ModuleType("streamlit.components.v1")
    components.html = _no_op
    components.iframe = _no_op
    components.declare_component = _no_op
    sys.modules["streamlit.components"] = types.ModuleType("streamlit.components")
    sys.modules["streamlit.components.v1"] = components
    st.components = sys.modules["streamlit.components"]
    sys.modules["streamlit"] = st
    return st


install_streamlit_mock()

from src import module_loader as ml  # noqa: E402

# Representative sample — 30 modules across categories
SAMPLE: List[str] = [
    # Math labs
    "stochastic_field_lab", "manifold_dynamics_lab", "spatial_stats_lab",
    "topology_info_lab", "dynamical_spectral_lab", "voxel_cosmos",
    # 3D / scientific
    "wind_flow_3d", "aurora_density_3d", "magnetic_globe_3d", "bloch_sphere_3d",
    "fluid_dynamics_3d", "crystal_lattice_3d",
    # Maps overlays (representative)
    "agriculture", "wine", "coffee", "earthquake", "weather",
    "biodiversity", "biodiv_global",
    # AI scoring / intelligence
    "ai_scoring", "smart_insights", "threat_matrix", "pattern_recognizer",
    "climate_risk_ai", "agriculture_ai",
    # Real-time
    "global_realtime", "realtime", "wildfires", "space_tracker",
    # Disasters / risk
    "volcanoes", "volcano_deep", "disaster",
]

PASS: List[str] = []
FAIL: List[Tuple[str, str]] = []
SKIP: List[Tuple[str, str]] = []


def main() -> int:
    print(f"[render-invoke] testing {len(SAMPLE)} representative modules\n")
    for mid in SAMPLE:
        if mid not in ml.MODULE_IMPORT_MAP:
            SKIP.append((mid, "not in IMPORT_MAP"))
            print(f"  SKIP  {mid}  (not in IMPORT_MAP)")
            continue
        path = ml.MODULE_IMPORT_MAP[mid]
        fn_name = ml.CUSTOM_FUNCTION_NAMES.get(mid, f"render_{mid}_tab")
        try:
            mod = importlib.import_module(path)
        except Exception as e:
            FAIL.append((mid, f"import: {type(e).__name__}: {e}"))
            print(f"  FAIL  {mid}  import: {type(e).__name__}: {e}")
            continue
        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            SKIP.append((mid, f"{fn_name} not callable"))
            print(f"  SKIP  {mid}  ({fn_name} not callable)")
            continue
        try:
            fn()
            PASS.append(mid)
            print(f"  PASS  {mid:<35}  ({fn_name})")
        except _StopRender:
            PASS.append(mid)
            print(f"  PASS  {mid:<35}  (st.stop()) ")
        except Exception as e:
            tb_last = traceback.format_exc().splitlines()[-1]
            FAIL.append((mid, f"{type(e).__name__}: {e}  [{tb_last[:80]}]"))
            print(f"  FAIL  {mid:<35}  {type(e).__name__}: {e}")

    print("\n" + "=" * 78)
    print(f"  PASS : {len(PASS)}")
    print(f"  FAIL : {len(FAIL)}")
    print(f"  SKIP : {len(SKIP)}")
    print("=" * 78)
    if FAIL:
        print("\n[failures]")
        for mid, msg in FAIL:
            print(f"  {mid:<35}  {msg}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
