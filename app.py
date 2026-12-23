import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from scipy.special import gammaln
import plotly.graph_objects as go
import re
import json
from io import BytesIO
import zipfile

st.set_page_config(
    page_title="Minitab DIY",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==============================================================================
# ปรับแต่ง CSS ให้ปุ่มใหญ่ กดง่าย หน้าตาสะอาดตา (Executive Light Clean)
# ==============================================================================
st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    div.stButton > button, div.stDownloadButton > button {
        min-height: 40px;
        font-size: 14px !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
        padding: 0.35rem 0.9rem !important;
        transition: all 0.15s ease-in-out;
    }
    div.stButton > button[kind="primary"] {
        background-color: #2563EB;
        border: none;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
        transform: translateY(-1px);
    }
    button[data-baseweb="tab"] {
        font-size: 15px !important;
        font-weight: 600 !important;
        padding: 10px 18px !important;
    }
    div[data-testid="stExpander"] {
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        background-color: #FFFFFF;
    }
    div[data-baseweb="select"] > div, input {
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# ฟังก์ชันช่วยเหลือพื้นฐาน (Helper Functions)
# ==============================================================================
def hex_to_rgba(hex_color, opacity=0.85):
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {opacity})"

def parse_spec_from_col(col_name):
    match = re.search(r"(\d+\.\d+)\s*[±\+\-]\s*(\d+\.\d+)", str(col_name))
    if match:
        target = float(match.group(1))
        tol = float(match.group(2))
        return round(target - tol, 6), target, round(target + tol, 6)
    return 0.3265, 0.3280, 0.3295

def fmt6(v):
    return np.format_float_positional(float(v), precision=6, unique=False, fractional=False, trim='-')

def c4(n):
    return np.sqrt(2.0 / (n - 1)) * np.exp(gammaln(n / 2.0) - gammaln((n - 1) / 2.0))

def calc_within(values, subgroup_size=1):
    x = np.asarray(values, dtype=float)
    if subgroup_size <= 1:
        mr = np.abs(np.diff(x))
        return mr.mean() / 1.128 if len(mr) > 0 else np.nan
    groups = [x[i:i + subgroup_size] for i in range(0, len(x), subgroup_size)]
    groups = [g for g in groups if len(g) > 1]
    if not groups:
        return np.nan
    ss = sum(((g - g.mean()) ** 2).sum() for g in groups)
    d = sum(len(g) - 1 for g in groups)
    return np.sqrt(ss / d) / c4(d + 1)

def calc_ad_normality(data):
    n = len(data)
    if n < 3:
        return None, None
    try:
        if float(np.std(data, ddof=1)) == 0:
            return None, None
        ad_stat = float(stats.anderson(data, dist='norm').statistic)
        if not np.isfinite(ad_stat):
            return None, None
        ad_star = ad_stat * (1 + 0.75/n + 2.25/(n**2))
        if ad_star >= 0.6:
            ad_pval = np.exp(1.2937 - 5.709*ad_star + 0.0186*(ad_star**2))
        elif ad_star >= 0.34:
            ad_pval = np.exp(0.9177 - 4.279*ad_star - 1.38*(ad_star**2))
        elif ad_star > 0.2:
            ad_pval = 1 - np.exp(-8.318 + 42.796*ad_star - 59.938*(ad_star**2))
        else:
            ad_pval = 1 - np.exp(-13.436 + 101.14*ad_star - 223.73*(ad_star**2))
        ad_pval = float(np.clip(ad_pval, 0.0001, 0.9999))
        return ad_stat, ad_pval
    except Exception:
        return None, None

MONTH_ORDER = {
    "jan": 1, "january": 1, "ม.ค.": 1, "มกราคม": 1,
    "feb": 2, "february": 2, "ก.พ.": 2, "กุมภาพันธ์": 2,
    "mar": 3, "march": 3, "มี.ค.": 3, "มีนาคม": 3,
    "apr": 4, "april": 4, "เม.ย.": 4, "เมษายน": 4,
    "may": 5, "พ.ค.": 5, "พฤษภาคม": 5,
    "jun": 6, "june": 6, "มิ.ย.": 6, "มิถุนายน": 6,
    "jul": 7, "july": 7, "ก.ค.": 7, "กรกฎาคม": 7,
    "aug": 8, "august": 8, "ส.ค.": 8, "สิงหาคม": 8,
    "sep": 9, "sept": 9, "september": 9, "ก.ย.": 9, "กันยายน": 9,
    "oct": 10, "october": 10, "ต.ค.": 10, "ตุลาคม": 10,
    "nov": 11, "november": 11, "พ.ย.": 11, "พฤศจิกายน": 11,
    "dec": 12, "december": 12, "ธ.ค.": 12, "ธันวาคม": 12
}

def smart_sort_key(val):
    s = str(val).strip()
    s_low = s.lower()
    if s_low in MONTH_ORDER:
        return (0, MONTH_ORDER[s_low], s_low)
    m_date = re.match(r"^(\d{1,2})\s*([a-zA-Zก-๙\.]+)$", s)
    if m_date and m_date.group(2).lower() in MONTH_ORDER:
        return (0, MONTH_ORDER[m_date.group(2).lower()], int(m_date.group(1)))
    try:
        return (1, float(s), "")
    except Exception:
        pass
    parts = [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]
    return (2, parts, s_low)

def smart_sort_list(items):
    return sorted(items, key=smart_sort_key)

NON_MEASUREMENT_NAMES = {"cavity", "cav", "mold", "date", "month", "con", "condition", "conditon", "lot", "machine", "shift", "operator", "group", "type", "inv"}

PALETTE = [
    "#3DB7E4", "#72A0E5", "#F4A261", "#2A9D8F", "#9B5DE5",
    "#E76F51", "#E9C46A", "#00BBF9", "#F15BB5", "#00F5D4",
    "#4CC9F0", "#4361EE", "#FF9F1C", "#2EC4B6", "#E63946",
    "#8ECAE6", "#B5838D", "#6D6875", "#8AC926", "#FFCA3A"
]

# ==============================================================================
# จัดการ Session State เริ่มต้น
# ==============================================================================
if "current_app" not in st.session_state:
    st.session_state.current_app = None

if "df" not in st.session_state:
    np.random.seed(42)
    df_init = pd.DataFrame({
        "B1_0.3282 ± 0.0015": np.round(np.random.normal(0.3278, 0.00018, 32), 5),
        "B2_0.2843 ± 0.0015": np.round(np.random.normal(0.2845, 0.00018, 32), 5),
        "Cav": [2]*32,
        "Month": ["June"]*8 + ["July"]*8 + ["Aug"]*8 + ["Sep"]*8,
        "INV": ["DllQ1110"]*4 + ["DllQ1179"]*4 + ["DllQ1305"]*4 + ["DllQ1443"]*4 + ["DllQ1567"]*4 + ["DllQ1639"]*4 + ["DllQ1769"]*4 + ["DllQ1823"]*4
    })
    df_init.index = np.arange(1, len(df_init) + 1)
    df_init.index.name = "Row"
    st.session_state.df = df_init

if "loaded_settings" not in st.session_state:
    st.session_state.loaded_settings = {}
if "editor_ver" not in st.session_state:
    st.session_state.editor_ver = 0

def clear_nb_dynamic_states():
    for k in list(st.session_state.keys()):
        if k.startswith(("ord_items_", "chk_", "grp_col_pick_", "row_range_")) or k in ("nb_y_vars", "nb_export_zip", "fa_export_zip"):
            del st.session_state[k]

# ==============================================================================
# หน้าแรก (Home Launcher) - การ์ดใหญ่ กดง่าย
# ==============================================================================
if st.session_state.current_app is None:
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align: center; font-size: 2.6rem; margin-bottom: 0.3rem;'>📊 Minitab DIY</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 1.1rem; color: #64748B; margin-bottom: 2.5rem;'>เลือกโหมดเครื่องมือวิเคราะห์คุณภาพที่ต้องการใช้งาน</p>", unsafe_allow_html=True)

    sp_l, col_app1, col_app2, sp_r = st.columns([0.4, 2, 2, 0.4], gap="large")

    with col_app1:
        with st.container(border=True):
            st.markdown("## 🛠️ FA prepare")
            st.markdown(
                "วิเคราะห์ข้อมูลสำหรับเตรียมรายงาน FA ครบในหน้าเดียว:\n\n"
                "- **Boxplot** แยกตาม Cavity พร้อมเส้น USL / Target / LSL\n"
                "- **Process Capability** (Histogram, Cp, Cpk, Pp, Ppk, Cpm)\n"
                "- **Probability Plot** (Normal - 95% CI) เช็ก P-Value และคลิกแก้จุดบนกราฟได้ทันที"
            )
            st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
            if st.button("🚀 เข้าใช้งาน FA prepare", type="primary", use_container_width=True):
                st.session_state.current_app = "FA"
                st.rerun()

    with col_app2:
        with st.container(border=True):
            st.markdown("## 📦 Normal Boxplot")
            st.markdown(
                "สร้างกราฟ Boxplot แบบละเอียดสไตล์ Minitab แท้:\n\n"
                "- **แยกกราฟอัตโนมัติ** รายพอยต์ (`B1`, `B2`, `B3`...)\n"
                "- **จัดกลุ่มหลายชั้น (1–4 ชั้น)** เลื่อนลำดับง่ายด้วยปุ่ม ⬆️/⬇️ และเลือกสีรายกลุ่มได้อิสระ\n"
                "- **รองรับ Inner Spec (± จาก Nominal)** และเซฟ Setting ลง Excel"
            )
            st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
            if st.button("🚀 เข้าใช้งาน Normal Boxplot", type="primary", use_container_width=True):
                st.session_state.current_app = "NB"
                st.rerun()

    st.stop()


# ==============================================================================
# ส่วนหัวเว็บ (Top Navigation Bar) + แถบอัปโหลดและตารางข้อมูล
# ==============================================================================
def render_top_bar_and_data(app_title, switch_label, switch_target):
    h_col1, h_col2, h_col3 = st.columns([3.5, 1, 1.2], vertical_alignment="center")
    with h_col1:
        st.markdown(f"<h1 style='margin: 0; font-size: 2rem;'>{app_title}</h1>", unsafe_allow_html=True)
    with h_col2:
        if st.button("🏠 หน้าแรก", use_container_width=True):
            st.session_state.current_app = None
            st.rerun()
    with h_col3:
        if st.button(switch_label, use_container_width=True):
            st.session_state.current_app = switch_target
            st.rerun()

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        u_col1, u_col2, u_col3 = st.columns([3.2, 1.1, 1], vertical_alignment="bottom")
        with u_col1:
            uploaded_file = st.file_uploader(
                "📁 อัปโหลดไฟล์ Excel (.xlsx) หรือ CSV (รองรับไฟล์ที่เซฟ Setting ไว้แล้ว)",
                type=["xlsx", "csv"],
                key=f"uploader_{st.session_state.current_app}"
            )
        with u_col2:
            if st.button("📥 โหลดข้อมูลเข้าตาราง", type="primary", use_container_width=True):
                if uploaded_file is not None:
                    if uploaded_file.name.endswith(".csv"):
                        temp_df = pd.read_csv(uploaded_file)
                        st.session_state.loaded_settings = {}
                    else:
                        xls = pd.ExcelFile(uploaded_file)
                        temp_df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
                        if "Settings" in xls.sheet_names:
                            settings_df = pd.read_excel(xls, sheet_name="Settings")
                            try:
                                settings_dict = json.loads(settings_df.iloc[0]["Config_JSON"])
                                st.session_state.loaded_settings = settings_dict
                                if "spec_table" in settings_dict:
                                    st.session_state.loaded_specs = pd.DataFrame(settings_dict["spec_table"])
                            except Exception:
                                st.warning("ไม่สามารถโหลดการตั้งค่าจากไฟล์ได้")
                                st.session_state.loaded_settings = {}
                        else:
                            st.session_state.loaded_settings = {}
                    clear_nb_dynamic_states()
                    if "Row" in temp_df.columns:
                        temp_df = temp_df.drop(columns=["Row"])
                    temp_df.index = np.arange(1, len(temp_df) + 1)
                    temp_df.index.name = "Row"
                    st.session_state.df = temp_df
                    st.session_state.editor_ver += 1
                    st.rerun()
                else:
                    st.warning("กรุณาเลือกไฟล์ก่อนกดโหลด")
        with u_col3:
            if st.button("🧹 ล้างตาราง", use_container_width=True):
                empty_df = pd.DataFrame({"B1_0.3282 ± 0.0015": [np.nan]*10, "Cav": [1]*10, "Month": [""]*10, "INV": [""]*10})
                empty_df.index = np.arange(1, len(empty_df) + 1)
                empty_df.index.name = "Row"
                st.session_state.df = empty_df
                st.session_state.loaded_settings = {}
                clear_nb_dynamic_states()
                if "loaded_specs" in st.session_state:
                    del st.session_state.loaded_specs
                st.session_state.editor_ver += 1
                st.rerun()

    st.session_state.df.index = np.arange(1, len(st.session_state.df) + 1)
    st.session_state.df.index.name = "Row"

    n_rows, n_cols = st.session_state.df.shape
    with st.expander(f"📝 ดู / แก้ไขตารางข้อมูล ({n_rows} แถว × {n_cols} คอลัมน์) — คลิกเพื่อก๊อปวางจาก Excel หรือแก้ตัวเลข", expanded=False):
        _cfg = {"_index": st.column_config.NumberColumn("Row #", format="%d")}
        for _c in st.session_state.df.columns:
            if str(_c).strip().lower() not in NON_MEASUREMENT_NAMES and pd.api.types.is_numeric_dtype(st.session_state.df[_c]):
                _cfg[_c] = st.column_config.NumberColumn(format="%.5f", step=0.00001)
        edited_df = st.data_editor(
            st.session_state.df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=False,
            column_config=_cfg,
            key=f"data_editor_{st.session_state.editor_ver}"
        )
        edited_df.index = np.arange(1, len(edited_df) + 1)
        edited_df.index.name = "Row"

    return edited_df


ls = st.session_state.loaded_settings


# ##############################################################################
# แอพที่ 1: 🛠️ FA prepare
# ##############################################################################
if st.session_state.current_app == "FA":
    edited_df = render_top_bar_and_data("🛠️ FA prepare", "📦 ไป Normal Boxplot", "NB")

    all_cols = edited_df.columns.tolist()
    num_cols = [c for c in all_cols if str(c).strip().lower() not in NON_MEASUREMENT_NAMES]
    if not num_cols:
        num_cols = all_cols

    with st.container(border=True):
        fa_tab1, fa_tab2, fa_tab3 = st.tabs([
            "⚙️ 1. ตั้งค่าพอยต์ & Spec",
            "🎨 2. ปรับแต่งสี & ขนาดกราฟ",
            "💾 3. เซฟข้อมูล & ดาวน์โหลดรูป ZIP"
        ])

        with fa_tab1:
            r1_c1, r1_c2, r1_c3, r1_c4 = st.columns([1.4, 1.3, 1.3, 1])
            with r1_c1:
                view_mode = st.radio("รูปแบบการแสดงผล:", ["🔍 ดูทีละพอยต์", "📜 ดูทั้งหมดพร้อมกัน"], horizontal=True)
            with r1_c2:
                default_grp_idx = all_cols.index("Cavity") + 1 if "Cavity" in all_cols else (all_cols.index("Cav") + 1 if "Cav" in all_cols else 0)
                group_col = st.selectbox("แบ่งกลุ่มตาม (เช่น Cavity):", ["ไม่แยกกลุ่ม"] + all_cols, index=default_grp_idx)
            with r1_c3:
                cavity_filter = "ทั้งหมด (Combined)"
                if group_col != "ไม่แยกกลุ่ม" and group_col in edited_df.columns:
                    unique_cavities = ["ทั้งหมด (Combined)"] + list(edited_df[group_col].dropna().unique())
                    cavity_filter = st.selectbox("กรองเฉพาะกลุ่ม:", unique_cavities)
                else:
                    st.selectbox("กรองเฉพาะกลุ่ม:", ["ทั้งหมด (Combined)"], disabled=True)
            with r1_c4:
                subgroup_size = st.number_input("Subgroup size", min_value=1, value=ls.get("subgroup_size", 32), step=1)

            if "ดูทีละพอยต์" in view_mode:
                r2_c1, r2_c2, r2_c3, r2_c4 = st.columns([2, 1, 1, 1])
                with r2_c1:
                    selected_col = st.selectbox("เลือกพอยต์ที่ต้องการวิเคราะห์:", num_cols)
                auto_lsl, auto_target, auto_usl = parse_spec_from_col(selected_col)
                with r2_c2:
                    lsl_input = st.number_input("LSL", value=auto_lsl, format="%.5f", step=0.0001)
                with r2_c3:
                    target_input = st.number_input("Target", value=auto_target, format="%.5f", step=0.0001)
                with r2_c4:
                    usl_input = st.number_input("USL", value=auto_usl, format="%.5f", step=0.0001)
                cols_to_plot = [selected_col]
            else:
                cols_to_plot = st.multiselect("เลือกพอยต์ที่จะแสดงทั้งหมด (ดึงค่า Spec จากชื่อคอลัมน์อัตโนมัติ):", num_cols, default=num_cols)

        with fa_tab2:
            s_c1, s_c2, s_c3, s_c4, s_c5 = st.columns([1, 1, 1.5, 1.5, 1.5])
            with s_c1:
                box_fill_hex = st.color_picker("สีพื้น Boxplot", ls.get("fa_fill_hex", "#72A0E5"))
            with s_c2:
                box_line_hex = st.color_picker("สีเส้นขอบ", ls.get("fa_line_hex", "#333333"))
            with s_c3:
                box_width_val = st.slider("ความอ้วนของกล่อง", 0.15, 0.70, ls.get("fa_box_width", 0.35), 0.05)
            with s_c4:
                box_gap_val = st.slider("ระยะห่างระหว่างกล่อง", 0.3, 2.5, ls.get("fa_box_gap", 1.0), 0.1)
            with s_c5:
                chart_height = st.slider("ความสูงของกราฟ (px)", 380, 700, ls.get("fa_chart_h", 480), 20)

    def get_filtered_data(df_in, col_name, grp_col, cav_val):
        temp_df = df_in[[col_name] + ([grp_col] if grp_col != "ไม่แยกกลุ่ม" else [])].copy()
        temp_df["Row_ID"] = temp_df.index
        temp_df[col_name] = pd.to_numeric(temp_df[col_name], errors='coerce')
        temp_df = temp_df.dropna(subset=[col_name])
        if grp_col != "ไม่แยกกลุ่ม" and cav_val != "ทั้งหมด (Combined)":
            temp_df = temp_df[temp_df[grp_col].astype(str) == str(cav_val)]
        return temp_df

    def create_boxplot(df_in, col_name, grp_col, lsl, target, usl):
        valid_df = df_in[[col_name] + ([grp_col] if grp_col != "ไม่แยกกลุ่ม" else [])].dropna(subset=[col_name]).copy()
        valid_df["Row_ID"] = valid_df.index
        valid_df[col_name] = pd.to_numeric(valid_df[col_name], errors='coerce')
        valid_df = valid_df.dropna(subset=[col_name])
        fig = go.Figure()
        fill_rgba = hex_to_rgba(box_fill_hex, 0.85)
        tick_pos, tick_txt = [], []
        n_g = valid_df[grp_col].nunique() if grp_col != "ไม่แยกกลุ่ม" else 1
        bw = min(box_width_val, box_gap_val * 0.95) if n_g > 1 else box_width_val

        if grp_col != "ไม่แยกกลุ่ม":
            for gi, (grp, grp_df) in enumerate(valid_df.groupby(grp_col)):
                pos = gi * box_gap_val
                tick_pos.append(pos)
                tick_txt.append(str(grp))
                fig.add_trace(go.Box(
                    x=[pos] * len(grp_df), y=grp_df[col_name], name=f"{grp_col} {grp}", width=bw,
                    whiskerwidth=0,
                    boxpoints='outliers', customdata=grp_df["Row_ID"],
                    hovertemplate="<b>Row #: %{customdata}</b><br>Value: %{y:.5f}<extra></extra>",
                    fillcolor=fill_rgba, line=dict(color=box_line_hex, width=1.5),
                    marker=dict(color="red", size=7, symbol="asterisk")
                ))
        else:
            tick_pos, tick_txt = [0], [col_name]
            fig.add_trace(go.Box(
                x=[0] * len(valid_df), y=valid_df[col_name], name=col_name, width=bw,
                whiskerwidth=0,
                boxpoints='outliers', customdata=valid_df["Row_ID"],
                hovertemplate="<b>Row #: %{customdata}</b><br>Value: %{y:.5f}<extra></extra>",
                fillcolor=fill_rgba, line=dict(color=box_line_hex, width=1.5),
                marker=dict(color="red", size=7, symbol="asterisk")
            ))

        fig.add_hline(y=usl, line_dash="dash", line_color="red", line_width=1.5, annotation_text=f" {usl}", annotation_position="right", annotation_font_color="black")
        fig.add_hline(y=target, line_dash="dash", line_color="limegreen", line_width=1.5, annotation_text=f" {target}", annotation_position="right", annotation_font_color="black")
        fig.add_hline(y=lsl, line_dash="dash", line_color="red", line_width=1.5, annotation_text=f" {lsl}", annotation_position="right", annotation_font_color="black")

        y_min = min(lsl, valid_df[col_name].min()) if len(valid_df) > 0 else lsl
        y_max = max(usl, valid_df[col_name].max()) if len(valid_df) > 0 else usl
        span = y_max - y_min if y_max > y_min else 0.003
        n_b = len(tick_pos)
        x_span = max((n_b - 1) * box_gap_val + 1.0, 2.0) if n_b > 1 else 1.0
        x_mid = (tick_pos[0] + tick_pos[-1]) / 2 if n_b > 0 else 0

        fig.update_layout(
            title=dict(text=f"<b>Boxplot of {col_name}</b>", x=0.5, xanchor='center'),
            xaxis_title=grp_col if grp_col != "ไม่แยกกลุ่ม" else "", yaxis_title=col_name,
            yaxis=dict(range=[y_min - span * 0.12, y_max + span * 0.12], tickformat=".4f", gridcolor="#EAEAEA", zeroline=False),
            xaxis=dict(tickmode='array', tickvals=tick_pos, ticktext=tick_txt, range=[x_mid - x_span / 2, x_mid + x_span / 2], gridcolor="#EAEAEA"),
            plot_bgcolor="white", paper_bgcolor="#E8E8E8", height=chart_height, margin=dict(l=70, r=70, t=55, b=50), showlegend=False
        )
        fig.update_xaxes(showline=True, linewidth=1, linecolor='#999999', mirror=True)
        fig.update_yaxes(showline=True, linewidth=1, linecolor='#999999', mirror=True)
        return fig

    def create_capability(df_in, col_name, grp_col, cav_val, lsl, target, usl, subgroup_size=1):
        valid_df = get_filtered_data(df_in, col_name, grp_col, cav_val)
        data = valid_df[col_name]
        n = len(data)
        if n == 0:
            return None, {}
        mean, std_overall = data.mean(), data.std(ddof=1) if n > 1 else 0.0001
        std_within = calc_within(data.values, subgroup_size)
        if not np.isfinite(std_within) or std_within <= 0:
            std_within = std_overall

        pp = (usl - lsl) / (6 * std_overall) if std_overall > 0 else 0
        ppl = (mean - lsl) / (3 * std_overall) if std_overall > 0 else 0
        ppu = (usl - mean) / (3 * std_overall) if std_overall > 0 else 0
        s_t = np.sqrt(((data - target) ** 2).sum() / n) if n > 0 else 0
        cpm = min(usl - target, target - lsl) / (3 * s_t) if s_t > 0 else 0
        cp = (usl - lsl) / (6 * std_within) if std_within > 0 else 0
        cpl = (mean - lsl) / (3 * std_within) if std_within > 0 else 0
        cpu = (usl - mean) / (3 * std_within) if std_within > 0 else 0

        obs_below = (data < lsl).sum() / n * 1e6 if n > 0 else 0
        obs_above = (data > usl).sum() / n * 1e6 if n > 0 else 0
        exp_bel_o = stats.norm.cdf(lsl, mean, std_overall)*1e6 if std_overall > 0 else 0
        exp_abv_o = (1 - stats.norm.cdf(usl, mean, std_overall))*1e6 if std_overall > 0 else 0
        exp_bel_w = stats.norm.cdf(lsl, mean, std_within)*1e6 if std_within > 0 else 0
        exp_abv_w = (1 - stats.norm.cdf(usl, mean, std_within))*1e6 if std_within > 0 else 0

        d_min, d_max = float(data.min()), float(data.max())
        ax_lo, ax_hi = min(lsl, d_min), max(usl, d_max)
        span = ax_hi - ax_lo if ax_hi > ax_lo else 0.003
        x_pad = span * 0.06
        x_range_lo, x_range_hi = ax_lo - x_pad, ax_hi + x_pad

        raw = span / 8
        mag = 10 ** np.floor(np.log10(raw))
        step = next((k * mag for k in (1, 2, 4, 5, 10) if k * mag >= raw * 0.999), 10 * mag)
        dec = max(0, int(np.ceil(-np.log10(step) - 1e-9)))
        t0 = np.ceil(ax_lo / step - 1e-9) * step
        ticks = np.arange(t0, ax_hi + step * 1e-6, step)
        bin_w = step / 8
        b_start = t0 - bin_w / 2
        b_start += np.floor((d_min - b_start) / bin_w) * bin_w
        b_end = b_start + bin_w * (np.floor((d_max - b_start) / bin_w) + 1)
        x_grid = np.linspace(x_range_lo, x_range_hi, 500)

        y_max_val = 1.0
        if std_overall > 0:
            y_max_val = max(y_max_val, float(stats.norm.pdf(mean, mean, std_overall)))
        if std_within > 0:
            y_max_val = max(y_max_val, float(stats.norm.pdf(mean, mean, std_within)))
        if n > 0 and bin_w > 0:
            bins_arr = np.arange(b_start, b_end + bin_w * 1.5, bin_w)
            if len(bins_arr) > 1:
                hist_vals, _ = np.histogram(data, bins=bins_arr, density=True)
                if len(hist_vals) > 0:
                    y_max_val = max(y_max_val, float(np.max(hist_vals)))

        fig = go.Figure()
        fig.add_trace(go.Histogram(x=data, histnorm='probability density', showlegend=False, xbins=dict(start=b_start, end=b_end, size=bin_w), marker_color="#7DA6D9", marker_line=dict(color="#1F3E7A", width=0.8)))
        if std_overall > 0:
            fig.add_trace(go.Scatter(x=x_grid, y=stats.norm.pdf(x_grid, mean, std_overall), mode='lines', showlegend=False, line=dict(color="#8B1A1A", width=1.8)))
        if std_within > 0:
            fig.add_trace(go.Scatter(x=x_grid, y=stats.norm.pdf(x_grid, mean, std_within), mode='lines', showlegend=False, line=dict(color="#555555", width=1.8, dash='dash')))

        PLOT_TOP = 0.865
        for xv, colr, lbl in [(lsl, "#8B1A1A", "LSL"), (target, "#0B6623", "Target"), (usl, "#8B1A1A", "USL")]:
            fig.add_vline(x=xv, line_dash="dash", line_color=colr, line_width=1.2)
            fig.add_annotation(x=xv, xref="x", y=PLOT_TOP, yref="paper", text=lbl, showarrow=False, yanchor="bottom", yshift=3, font=dict(color=colr, size=15))

        def _t(x, y, text, anchor="left", size=14, italic=False, bold=False):
            txt = f"<b>{text}</b>" if bold else text
            txt = f"<i>{txt}</i>" if italic else txt
            fig.add_annotation(x=x, y=y, xref="paper", yref="paper", text=txt, showarrow=False, xanchor=anchor, yanchor="middle", font=dict(size=size, color="#222222"))

        _t(0.5, 0.955, f"Process Capability Report for {col_name}", "center", 24)
        _t(0.155, 0.838, "Process Data", "center")
        for yy, (lb, vv) in zip([0.812, 0.784, 0.758, 0.730, 0.702, 0.673, 0.646], [("LSL", fmt6(lsl)), ("Target", fmt6(target)), ("USL", fmt6(usl)), ("Sample Mean", fmt6(mean)), ("Sample N", f"{n}"), ("StDev(Overall)", fmt6(std_overall)), ("StDev(Within)", fmt6(std_within))]):
            _t(0.03, yy, lb)
            _t(0.152, yy, vv)

        fig.add_shape(type="line", xref="paper", yref="paper", x0=0.748, x1=0.800, y0=0.840, y1=0.840, line=dict(color="#8B1A1A", width=2))
        fig.add_shape(type="line", xref="paper", yref="paper", x0=0.748, x1=0.800, y0=0.812, y1=0.812, line=dict(color="#555555", width=2, dash="dash"))
        _t(0.809, 0.840, "Overall")
        _t(0.809, 0.812, "Within")
        _t(0.863, 0.759, "Overall Capability", "center")
        for yy, (lb, vv) in zip([0.731, 0.705, 0.677, 0.649, 0.621], [("Pp", pp), ("PPL", ppl), ("PPU", ppu), ("Ppk", min(ppl, ppu)), ("Cpm", cpm)]):
            _t(0.815, yy, lb)
            _t(0.878, yy, f"{vv:.2f}")
        _t(0.862, 0.586, "Potential (Within) Capability", "center")
        for yy, (lb, vv) in zip([0.552, 0.524, 0.496, 0.468], [("Cp", cp), ("CPL", cpl), ("CPU", cpu), ("Cpk", min(cpl, cpu))]):
            _t(0.815, yy, lb)
            _t(0.878, yy, f"{vv:.2f}")

        col_x = [0.2227, 0.381, 0.5346]
        _t(0.284, 0.216, "Performance", "center")
        for cx, hd in zip(col_x, ["Observed", "Expected Overall", "Expected Within"]):
            _t(cx, 0.189, hd, "right")
        for lb, vals, yy in [("PPM < LSL", [obs_below, exp_bel_o, exp_bel_w], 0.162), ("PPM > USL", [obs_above, exp_abv_o, exp_abv_w], 0.134), ("PPM Total", [obs_below+obs_above, exp_bel_o+exp_abv_o, exp_bel_w+exp_abv_w], 0.107)]:
            _t(0.036, yy, lb)
            for cx, vv in zip(col_x, vals):
                _t(cx, yy, f"{vv:.2f}", "right")
        _t(0.02, 0.025, "The actual process spread is represented by 6 sigma.", "left", 17, italic=True)

        fig.update_layout(
            xaxis=dict(domain=[0.306, 0.721], range=[x_range_lo, x_range_hi], tickmode='array', tickvals=ticks, ticktext=[f"{t:.{dec}f}" for t in ticks], tickangle=-45, showgrid=True, gridcolor="#E6E6E6", showline=True, linecolor="#888888", mirror=True),
            yaxis=dict(domain=[0.359, PLOT_TOP], range=[0, y_max_val * 1.08], showticklabels=False, showgrid=True, gridcolor="#E6E6E6", zeroline=False, showline=True, linecolor="#888888", mirror=True, nticks=6),
            bargap=0, showlegend=False, plot_bgcolor="white", paper_bgcolor="#DDDDDD", height=720, margin=dict(l=0, r=0, t=0, b=0)
        )
        metrics = {"N": n, "Mean": mean, "StDev(Overall)": std_overall, "StDev(Within)": std_within, "Cp": cp, "Cpk": min(cpl, cpu), "Pp": pp, "Ppk": min(ppl, ppu), "Cpm": cpm}
        return fig, metrics

    def diagnose_capability(data, lsl, target, usl, subgroup_size=1):
        x = np.asarray(data, dtype=float)
        n = len(x)
        mean = x.mean()
        s = x.std(ddof=1)
        dx = np.diff(x)
        mr = np.abs(dx)
        cands = {
            "Average MR: MRbar/1.128 (w=2)": mr.mean() / 1.128,
            "Median MR: MR-median/0.954 (w=2)": np.median(mr) / 0.954,
            "Sqrt of MSSD: sqrt(Σ(Δx)²/(2(n-1)))": np.sqrt((dx ** 2).sum() / (2 * (n - 1))),
            "StDev Overall (s)": s
        }
        if subgroup_size > 1:
            groups = [x[i:i + subgroup_size] for i in range(0, n, subgroup_size)]
            groups = [g for g in groups if len(g) > 1]
            if groups:
                ss = sum(((g - g.mean()) ** 2).sum() for g in groups)
                d = sum(len(g) - 1 for g in groups)
                sp = np.sqrt(ss / d)
                cands[f"Pooled StDev (size={subgroup_size}) ไม่หาร c4"] = sp
                cands[f"Pooled StDev (size={subgroup_size}) หาร c4(d+1)"] = sp / c4(d + 1)
        rows, cpm_rows = [], []
        for name, sg in cands.items():
            if not np.isfinite(sg) or sg <= 0:
                continue
            cpl, cpu = (mean - lsl) / (3 * sg), (usl - mean) / (3 * sg)
            rows.append({"วิธีประมาณ σ": name, "StDev(Within)": f"{sg:.7f}", "Cp": f"{(usl - lsl) / (6 * sg):.4f}", "CPL": f"{cpl:.4f}", "CPU": f"{cpu:.4f}", "Cpk": f"{min(cpl, cpu):.4f}"})
        half = min(usl - target, target - lsl)
        ss_t = ((x - target) ** 2).sum()
        for name, val in {
            "min(USL-T, T-LSL) / (3·sqrt(Σ(x-T)²/(n-1)))": half / (3 * np.sqrt(ss_t / (n - 1))),
            "(USL-LSL) / (6·sqrt(s² + (mean-T)²))": (usl - lsl) / (6 * np.sqrt(s ** 2 + (mean - target) ** 2)),
            "(USL-LSL) / (6·sqrt(Σ(x-T)²/n))": (usl - lsl) / (6 * np.sqrt(ss_t / n))
        }.items():
            cpm_rows.append({"สูตร Cpm": name, "Cpm": f"{val:.4f}"})
        return pd.DataFrame(rows), pd.DataFrame(cpm_rows)

    def create_prob_plot(df_in, col_name, grp_col, cav_val):
        valid_df = get_filtered_data(df_in, col_name, grp_col, cav_val)
        data = valid_df[col_name]
        n = len(data)
        if n < 3:
            return None, 1.0, 1.0, 0, 0, n
        mean, std_overall = data.mean(), data.std(ddof=1) if n > 1 else 0.0001
        ad_stat, ad_pval = calc_ad_normality(data)
        if ad_stat is None or ad_pval is None:
            return None, 1.0, 1.0, mean, std_overall, n

        sorted_df = valid_df.sort_values(by=col_name).reset_index(drop=True)
        probs = (np.arange(1, n + 1) - 0.3) / (n + 0.4) * 100
        z_scores = stats.norm.ppf(probs / 100.0)

        z_lo = min(float(z_scores.min()), float(stats.norm.ppf(0.01)))
        z_hi = max(float(z_scores.max()), float(stats.norm.ppf(0.99)))
        z_grid = np.linspace(z_lo, z_hi, 200)
        fit_x = mean + z_grid * std_overall
        z_crit = stats.norm.ppf(0.975)
        se_x = std_overall * np.sqrt(1.0 / n + (z_grid ** 2) / (2.0 * (n - 1)))
        ci_low = fit_x - z_crit * se_x
        ci_high = fit_x + z_crit * se_x

        tick_probs = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99]
        if probs.min() < 1:
            tick_probs = [0.1] + tick_probs
        if probs.max() > 99:
            tick_probs = tick_probs + [99.9]
        tick_z = stats.norm.ppf(np.array(tick_probs) / 100.0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sorted_df[col_name], y=z_scores, mode='markers', name='Data',
            marker=dict(size=9, color=box_fill_hex, line=dict(width=1.2, color=box_line_hex)),
            customdata=np.stack((sorted_df["Row_ID"], probs, sorted_df[grp_col] if grp_col != "ไม่แยกกลุ่ม" else ["-"]*n), axis=-1),
            hovertemplate="<b>⚠️ Row #: %{customdata[0]}</b> (Cavity: %{customdata[2]})<br>Value: %{x:.5f}<br>Percent: %{customdata[1]:.1f}%<extra></extra>"
        ))
        fig.add_trace(go.Scatter(
            x=fit_x, y=z_grid, mode='lines', name='Fit Line',
            line=dict(color='#991B1B', width=1.8), hoverinfo='skip'
        ))
        fig.add_trace(go.Scatter(
            x=ci_low, y=z_grid, mode='lines', name='95% CI Lower',
            line=dict(color='#991B1B', width=1.2), hoverinfo='skip'
        ))
        fig.add_trace(go.Scatter(
            x=ci_high, y=z_grid, mode='lines', name='95% CI Upper',
            line=dict(color='#991B1B', width=1.2), hoverinfo='skip'
        ))

        fig.update_layout(
            title=dict(text=f"<b>Probability Plot of {col_name}</b><br><sup>Normal - 95% CI | AD = {ad_stat:.3f}, P-Value = {ad_pval:.4f}</sup>", x=0.5, xanchor='center'),
            xaxis=dict(title="Measurement", tickformat=".4f", gridcolor="#EAEAEA"),
            yaxis=dict(title="Percent", tickmode='array', tickvals=tick_z, ticktext=[str(p) for p in tick_probs], range=[z_lo, z_hi], gridcolor="#EAEAEA"),
            plot_bgcolor="white", paper_bgcolor="#E8E8E8", height=chart_height, margin=dict(l=60, r=40, t=65, b=50), showlegend=False
        )
        fig.update_xaxes(showline=True, linewidth=1, linecolor='#999999', mirror=True)
        fig.update_yaxes(showline=True, linewidth=1, linecolor='#999999', mirror=True)
        return fig, ad_stat, ad_pval, mean, std_overall, n

    def to_excel_fa(df):
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, index=True, sheet_name='Adjusted_Data')
            settings_json = json.dumps({
                "subgroup_size": subgroup_size,
                "fa_fill_hex": box_fill_hex,
                "fa_line_hex": box_line_hex,
                "fa_box_width": box_width_val,
                "fa_box_gap": box_gap_val,
                "fa_chart_h": chart_height
            })
            pd.DataFrame({"Config_JSON": [settings_json]}).to_excel(writer, index=False, sheet_name="Settings")
        return output.getvalue()

    with fa_tab3:
        ex_c1, ex_c2 = st.columns([1.2, 2.3], gap="large")
        with ex_c1:
            st.markdown("##### 💾 บันทึกไฟล์ข้อมูล")
            st.download_button(
                label="💾 เซฟตาราง + การตั้งค่า (.xlsx)",
                data=to_excel_fa(edited_df),
                file_name="FA_prepare_data.xlsx",
                use_container_width=True
            )
        with ex_c2:
            st.markdown("##### 🖼️ ดาวน์โหลดรูปกราฟทั้งหมดเป็น ZIP")
            EXPORT_TYPES = ["Boxplot", "Process Capability", "Probability Plot"]
            z1, z2 = st.columns(2)
            with z1:
                export_cols = st.multiselect("พอยต์ที่จะ export:", num_cols, default=num_cols)
            with z2:
                export_types = st.multiselect("ชนิดกราฟ:", EXPORT_TYPES, default=EXPORT_TYPES)
            zw1, zw2, zbtn = st.columns([1, 1, 1.5], vertical_alignment="bottom")
            with zw1:
                export_w = st.number_input("กว้าง (px)", min_value=300, max_value=1600, value=600, step=50, key="fa_w")
            with zw2:
                export_h = st.number_input("สูง (px)", min_value=300, max_value=1200, value=480, step=20, key="fa_h")
            with zbtn:
                if st.button("🖼️ สร้างไฟล์ ZIP", type="primary", use_container_width=True):
                    if not export_cols or not export_types:
                        st.warning("เลือกพอยต์และชนิดกราฟอย่างน้อยอย่างละ 1")
                    else:
                        try:
                            with st.spinner(f"กำลังสร้างรูป {len(export_cols)} พอยต์..."):
                                cav_tag = "" if cavity_filter == "ทั้งหมด (Combined)" else f"_Cavity{cavity_filter}"
                                files = {t: [] for t in export_types}
                                for i, col_name in enumerate(export_cols, 1):
                                    if "ดูทีละพอยต์" in view_mode and col_name == selected_col:
                                        c_lsl, c_target, c_usl = lsl_input, target_input, usl_input
                                    else:
                                        c_lsl, c_target, c_usl = parse_spec_from_col(col_name)

                                    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", str(col_name)).strip("_")
                                    base = f"{i:02d}_{safe}{cav_tag}"
                                    if "Boxplot" in export_types:
                                        f = create_boxplot(edited_df, col_name, group_col, c_lsl, c_target, c_usl)
                                        files["Boxplot"].append((f"{base}_boxplot.png", f.to_image(format="png", width=int(export_w), height=int(export_h), scale=2)))
                                    if "Process Capability" in export_types:
                                        f, _m = create_capability(edited_df, col_name, group_col, cavity_filter, c_lsl, c_target, c_usl, subgroup_size)
                                        if f is not None:
                                            files["Process Capability"].append((f"{base}_capability.png", f.to_image(format="png", width=1000, height=720, scale=2)))
                                    if "Probability Plot" in export_types:
                                        f = create_prob_plot(edited_df, col_name, group_col, cavity_filter)[0]
                                        if f is not None:
                                            files["Probability Plot"].append((f"{base}_probplot.png", f.to_image(format="png", width=int(export_w), height=int(export_h), scale=2)))

                                buf = BytesIO()
                                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                                    if len(export_types) > 1:
                                        export_file_names = {"Boxplot": "boxplot", "Process Capability": "process_capability", "Probability Plot": "probability_plot"}
                                        for t, items in files.items():
                                            for name, b in items:
                                                zf.writestr(f"{export_file_names[t]}/{name}", b)
                                    else:
                                        for t, items in files.items():
                                            for name, b in items:
                                                zf.writestr(name, b)
                                st.session_state.fa_export_zip = buf.getvalue()
                        except Exception as e:
                            st.session_state.pop("fa_export_zip", None)
                            st.error(f"สร้างรูปไม่สำเร็จ: {e}")

            if "fa_export_zip" in st.session_state:
                st.download_button("⬇️ ดาวน์โหลดกราฟ (.zip)", data=st.session_state.fa_export_zip, file_name="fa_charts.zip", mime="application/zip", use_container_width=True)

    # --- แถบสรุปพอยต์ที่ P-Value < 0.05 ---
    non_normal_rows = []
    checked_points = 0
    for _col in num_cols:
        _vdf = get_filtered_data(edited_df, _col, group_col, cavity_filter)
        _ad, _pv = calc_ad_normality(_vdf[_col])
        if _pv is not None:
            checked_points += 1
            if _pv < 0.05:
                non_normal_rows.append({
                    "Point": _col,
                    "N": len(_vdf),
                    "AD": round(_ad, 3),
                    "P-Value": round(_pv, 4)
                })

    if checked_points > 0:
        if non_normal_rows:
            non_normal_rows.sort(key=lambda x: x["P-Value"])
            summary_tags = "  |  ".join([f"**{r['Point']}** (`P = {r['P-Value']:.4f}`)" for r in non_normal_rows])
            st.error(f"⚠️ **พบ {len(non_normal_rows)} / {checked_points} พอยต์ที่ P-Value < 0.05 (Non-Normal):**\n\n{summary_tags}")
            with st.expander(f"📋 ดูตารางรายชื่อพอยต์ที่ P-Value < 0.05 ({len(non_normal_rows)} พอยต์)", expanded=False):
                st.dataframe(pd.DataFrame(non_normal_rows), use_container_width=True, hide_index=True)
        else:
            st.success(f"✅ **ผ่าน Normality Test ทุกพอยต์** (P-Value ≥ 0.05 ทั้งหมด {checked_points} พอยต์)")

    tab1, tab2, tab3 = st.tabs(["📦 1. Boxplot", "📈 2. Process Capability", "🎯 3. Probability Plot"])
    with tab1:
        if "ดูทีละพอยต์" in view_mode:
            c_left, c_center, c_right = st.columns([0.8, 2.6, 0.8])
            with c_center:
                st.plotly_chart(create_boxplot(edited_df, selected_col, group_col, lsl_input, target_input, usl_input), use_container_width=True)
        else:
            grid_cols = st.columns(2)
            for idx, col_name in enumerate(cols_to_plot):
                c_lsl, c_target, c_usl = parse_spec_from_col(col_name)
                with grid_cols[idx % 2]:
                    st.plotly_chart(create_boxplot(edited_df, col_name, group_col, c_lsl, c_target, c_usl), use_container_width=True)
    with tab2:
        if "ดูทีละพอยต์" in view_mode:
            fig_c, m = create_capability(edited_df, selected_col, group_col, cavity_filter, lsl_input, target_input, usl_input, subgroup_size)
            if m:
                st.plotly_chart(fig_c, use_container_width=True)
                with st.expander("🔬 วินิจฉัย: เทียบกับค่าใน Minitab", expanded=False):
                    _d = get_filtered_data(edited_df, selected_col, group_col, cavity_filter)[selected_col]
                    _w_df, _cpm_df = diagnose_capability(_d.values, lsl_input, target_input, usl_input, subgroup_size)
                    st.caption(f"N = {len(_d)} | Mean = {_d.mean():.7f} | LSL/T/USL = {lsl_input} / {target_input} / {usl_input}")
                    st.dataframe(_w_df.set_index("วิธีประมาณ σ"), use_container_width=True)
                    st.dataframe(_cpm_df.set_index("สูตร Cpm"), use_container_width=True)
        else:
            for idx, col_name in enumerate(cols_to_plot):
                c_lsl, c_target, c_usl = parse_spec_from_col(col_name)
                fig_c, m = create_capability(edited_df, col_name, group_col, cavity_filter, c_lsl, c_target, c_usl, subgroup_size)
                if m:
                    st.plotly_chart(fig_c, use_container_width=True)
                    st.divider()
    with tab3:
        if "ดูทีละพอยต์" in view_mode:
            fig_p, ad_stat, ad_pval, mean, std, n = create_prob_plot(edited_df, selected_col, group_col, cavity_filter)
            if fig_p is not None and n >= 3:
                c1, c2 = st.columns([2.5, 1])
                with c1:
                    event = st.plotly_chart(fig_p, use_container_width=True, on_select="rerun", selection_mode="points", key=f"prob_plot_single_{st.session_state.editor_ver}")
                with c2:
                    st.markdown("##### 🎯 Normality Test")
                    if ad_pval >= 0.05:
                        st.success(f"✅ **Normal Distribution**\n\n(P-Value = {ad_pval:.4f} ≥ 0.05)")
                    else:
                        st.error(f"❌ **Non-Normal**\n\n(P-Value = {ad_pval:.4f} < 0.05)")
                    st.metric("P-Value (Anderson-Darling)", f"{ad_pval:.4f}")
                    st.metric("AD Statistic", f"{ad_stat:.3f}")
                    st.metric("Mean / StDev", f"{mean:.5f} / {std:.6f}")
                    st.info("💡 **ทริค:** คลิกจุดบนกราฟ (กด Shift ค้าง) แล้วแก้ค่าจุดที่เลือกด้านล่าง")
                try:
                    _pts = event["selection"]["points"]
                except Exception:
                    _pts = []
                _sd = get_filtered_data(edited_df, selected_col, group_col, cavity_filter).sort_values(by=selected_col).reset_index(drop=True)
                _sel_ids = []
                for _p in _pts:
                    if _p.get("curve_number", 0) != 0:
                        continue
                    _i = _p.get("point_index", _p.get("point_number"))
                    if _i is not None and 0 <= int(_i) < len(_sd):
                        _rid = int(_sd.loc[int(_i), "Row_ID"])
                        if _rid not in _sel_ids:
                            _sel_ids.append(_rid)
                if _sel_ids:
                    st.markdown("##### ✏️ แก้ค่าจุดที่เลือก")
                    _new_vals = {}
                    _ecols = st.columns(min(len(_sel_ids), 4))
                    for _k, _rid in enumerate(_sel_ids[:8]):
                        _cur = float(edited_df.loc[_rid, selected_col])
                        with _ecols[_k % len(_ecols)]:
                            _new_vals[_rid] = st.number_input(f"Row #{_rid}", value=_cur, format="%.5f", step=0.00001, key=f"newval_{selected_col}_{_rid}_{st.session_state.editor_ver}")
                    if st.button("✅ อัปเดตค่าลงตาราง", type="primary"):
                        _new_df = edited_df.copy()
                        for _rid, _v in _new_vals.items():
                            _new_df.loc[_rid, selected_col] = _v
                        st.session_state.df = _new_df
                        st.session_state.editor_ver += 1
                        st.rerun()
        else:
            grid_cols = st.columns(2)
            for idx, col_name in enumerate(cols_to_plot):
                fig_p, ad_stat, ad_pval, mean, std, n = create_prob_plot(edited_df, col_name, group_col, cavity_filter)
                if fig_p is not None and n >= 3:
                    with grid_cols[idx % 2]:
                        st.plotly_chart(fig_p, use_container_width=True)


# ##############################################################################
# แอพที่ 2: 📦 Normal Boxplot (Minitab Authentic Layout + Wide User-Friendly UI)
# ##############################################################################
elif st.session_state.current_app == "NB":
    edited_df = render_top_bar_and_data("📦 Normal Boxplot", "🛠️ ไป FA prepare", "FA")

    all_cols = edited_df.columns.tolist()
    default_y_cols = [c for c in all_cols if str(c).strip().lower() not in NON_MEASUREMENT_NAMES]
    if not default_y_cols:
        default_y_cols = all_cols

    with st.container(border=True):
        nb_tab1, nb_tab2, nb_tab3, nb_tab4, nb_tab5 = st.tabs([
            "📊 1. พอยต์ & กลุ่ม",
            "🔢 2. เรียงลำดับ Box",
            "📏 3. เส้น Spec & Inner (±)",
            "🎨 4. สี / ขนาด & กรองแถว",
            "💾 5. เซฟไฟล์ & โหลดรูป ZIP"
        ])

        # --- แท็บ 1: พอยต์ & กลุ่ม ---
        with nb_tab1:
            t1_r1_c1, t1_r1_c2, t1_r1_c3 = st.columns([1.6, 1.8, 1.2], vertical_alignment="center")
            with t1_r1_c1:
                plot_scope = st.radio(
                    "จำนวนพอยต์ที่ต้องการพล็อต:",
                    ["📊 หลายพอยต์ (B1, B2...)", "🎯 พอยต์เดียว"],
                    index=ls.get("plot_scope_idx", 0),
                    horizontal=True
                )
            with t1_r1_c2:
                multi_y_display = st.radio(
                    "รูปแบบการจัดวางเมื่อมีหลายพอยต์:",
                    ["📄 แยกกราฟคนละใบ", "📊 รวมในกราฟเดียวกัน"],
                    index=ls.get("multi_y_display_idx", 0),
                    horizontal=True
                )
            with t1_r1_c3:
                panel_cols_count = st.radio(
                    "จำนวนคอลัมน์กราฟ:",
                    [1, 2],
                    index=ls.get("panel_cols_count_idx", 1),
                    horizontal=True
                )

            t1_r2_c1, t1_r2_c2 = st.columns([1.6, 1.4], gap="large")
            with t1_r2_c1:
                if "พอยต์เดียว" in plot_scope:
                    y_var = st.selectbox("เลือกพอยต์ (Graph Variable Y):", default_y_cols)
                    y_vars = [y_var] if y_var else []
                else:
                    saved_y_vars = ls.get("nb_y_vars", default_y_cols)
                    known_cols = set(ls.get("known_cols", []))
                    if "nb_y_vars" not in st.session_state or not set(st.session_state.nb_y_vars).issubset(set(all_cols)):
                        init_y = [y for y in saved_y_vars if y in all_cols] if saved_y_vars else list(default_y_cols)
                        if known_cols:
                            for col_new in default_y_cols:
                                if col_new not in known_cols and col_new not in init_y:
                                    init_y.append(col_new)
                        st.session_state.nb_y_vars = init_y if init_y else default_y_cols
                    yb1, yb2 = st.columns(2)
                    if yb1.button("✅ เลือกทุกพอยต์", use_container_width=True):
                        st.session_state.nb_y_vars = default_y_cols
                    if yb2.button("🧹 ล้างเหลือ 1 พอยต์", use_container_width=True):
                        st.session_state.nb_y_vars = default_y_cols[:1]
                    y_vars = st.multiselect("เลือกพอยต์ (Graph Variables Y):", all_cols, key="nb_y_vars")

            with t1_r2_c2:
                cat_candidates = [c for c in all_cols if c not in y_vars] + [c for c in y_vars]
                default_grps = ls.get("group_vars", [c for c in all_cols if str(c).strip().lower() in {"cav", "cavity", "month", "date", "con", "condition", "conditon", "mold", "inv"} and c not in y_vars])
                group_vars = st.multiselect(
                    "แบ่งกลุ่มตาม (เรียงชั้นนอกสุด -> ในสุด สูงสุด 4 ชั้น):",
                    cat_candidates,
                    default=[g for g in default_grps if g in cat_candidates][:4],
                    max_selections=4,
                    help="ตัวแรกจะอยู่ชั้นล่างสุด (นอกสุด) ตัวสุดท้ายอยู่ติดแกน X (ในสุด) หากไม่เลือกจะเป็น Simple Boxplot"
                )
                saved_split = ls.get("split_by_col", "ไม่แยกเพิ่ม")
                split_by_col = st.selectbox(
                    "แยกกราฟเพิ่มตามคอลัมน์อื่น (By variable):",
                    ["ไม่แยกเพิ่ม"] + all_cols,
                    index=(["ไม่แยกเพิ่ม"] + all_cols).index(saved_split) if saved_split in (["ไม่แยกเพิ่ม"] + all_cols) else 0
                )

        # --- แท็บ 2: เรียงลำดับ Box แบบกดปุ่ม ⬆️ / ⬇️ และติ๊กซ่อน-แสดง (โชว์ข้อมูลใหม่ให้อัตโนมัติ) ---
        custom_orders = {}
        hidden_orders = {}
        with nb_tab2:
            if not group_vars:
                st.info("ยังไม่ได้เลือกคอลัมน์แบ่งกลุ่มในแท็บ '1. พอยต์ & กลุ่ม'")
            else:
                st.caption("💡 กดปุ่ม **⬆️ / ⬇️** เพื่อเลื่อนลำดับได้ทันที (บน → ล่าง = ซ้าย → ขวาบนกราฟ) และติ๊กออกหากต้องการซ่อนบางรายการ (ข้อมูลที่เพิ่มใหม่จะแสดงให้อัตโนมัติ)")
                saved_orders = ls.get("custom_orders", {})
                saved_hidden = ls.get("hidden_orders", {})
                ord_cols = st.columns(min(len(group_vars), 2), gap="medium")

                for idx_g, gv in enumerate(group_vars):
                    raw_unique = [str(v) for v in edited_df[gv].dropna().unique() if str(v).strip() != ""]
                    auto_sorted = smart_sort_list(raw_unique)
                    state_key = f"ord_items_{gv}"

                    if state_key not in st.session_state:
                        if gv in saved_orders and saved_orders[gv]:
                            s_list = [v for v in saved_orders[gv] if v in auto_sorted]
                            h_set = set(str(x) for x in saved_hidden.get(gv, []))
                            # ข้อมูลที่เพิ่งเพิ่มใหม่ (ไม่ได้อยู่ใน saved_orders และไม่ได้ถูกตั้งใจซ่อน) ให้แสดงอัตโนมัติ
                            new_vals = [v for v in auto_sorted if v not in s_list and v not in h_set]
                            hid_vals = [v for v in auto_sorted if v not in s_list and v in h_set]
                            st.session_state[state_key] = (
                                [{"val": v, "show": True} for v in s_list]
                                + [{"val": v, "show": True} for v in new_vals]
                                + [{"val": v, "show": False} for v in hid_vals]
                            )
                        else:
                            st.session_state[state_key] = [{"val": v, "show": True} for v in auto_sorted]
                    else:
                        existing = [it for it in st.session_state[state_key] if it["val"] in auto_sorted]
                        existing_vals = {it["val"] for it in existing}
                        for v in auto_sorted:
                            if v not in existing_vals:
                                existing.append({"val": v, "show": True})
                        st.session_state[state_key] = existing

                    items = st.session_state[state_key]

                    with ord_cols[idx_g % len(ord_cols)]:
                        with st.container(border=True):
                            hdr_l, hdr_r = st.columns([2.2, 1.3], vertical_alignment="center")
                            with hdr_l:
                                st.markdown(f"**ลำดับของ `{gv}`** ({sum(1 for x in items if x['show'])}/{len(items)})")
                            with hdr_r:
                                if st.button("🔄 เรียงอัตโนมัติ", key=f"rst_ord_{gv}", use_container_width=True):
                                    st.session_state[state_key] = [{"val": v, "show": True} for v in auto_sorted]
                                    for v in auto_sorted:
                                        st.session_state[f"chk_{gv}_{v}_{st.session_state.editor_ver}"] = True
                                    st.rerun()

                            box_h = min(310, max(110, len(items) * 52 + 16))
                            with st.container(height=box_h, border=False):
                                for i_row, it in enumerate(items):
                                    rc1, rc2, rc3, rc4 = st.columns([0.55, 2.7, 0.75, 0.75], vertical_alignment="center")
                                    with rc1:
                                        new_show = st.checkbox(
                                            "แสดง",
                                            value=it["show"],
                                            key=f"chk_{gv}_{it['val']}_{st.session_state.editor_ver}",
                                            label_visibility="collapsed"
                                        )
                                        it["show"] = new_show
                                    with rc2:
                                        if it["show"]:
                                            st.markdown(f"**{i_row + 1}.** {it['val']}")
                                        else:
                                            st.markdown(f"<span style='color:#94A3B8; text-decoration: line-through;'>{i_row + 1}. {it['val']}</span>", unsafe_allow_html=True)
                                    with rc3:
                                        if st.button("⬆️", key=f"up_{gv}_{i_row}", disabled=(i_row == 0), use_container_width=True):
                                            items[i_row - 1], items[i_row] = items[i_row], items[i_row - 1]
                                            st.session_state[state_key] = items
                                            st.rerun()
                                    with rc4:
                                        if st.button("⬇️", key=f"dn_{gv}_{i_row}", disabled=(i_row == len(items) - 1), use_container_width=True):
                                            items[i_row + 1], items[i_row] = items[i_row], items[i_row + 1]
                                            st.session_state[state_key] = items
                                            st.rerun()

                    selected_vals = [it["val"] for it in items if it["show"]]
                    custom_orders[gv] = selected_vals if selected_vals else auto_sorted
                    hidden_orders[gv] = [it["val"] for it in items if not it["show"]]

        # --- แท็บ 3: เส้น Spec & Inner (±) ---
        with nb_tab3:
            sp_c1, sp_c2, sp_c3, sp_c4 = st.columns([1.2, 1.5, 1.5, 1.5], vertical_alignment="bottom")
            with sp_c1:
                show_spec_nb = st.checkbox("แสดงเส้น Spec บนกราฟ", value=ls.get("show_spec_nb", True))
            with sp_c2:
                use_inner_spec = st.checkbox("เปิดใช้เส้น Inner Spec (±)", value=ls.get("use_inner_spec", True))
            with sp_c3:
                global_inner_dev = st.number_input(
                    "Inner Spec เบี่ยงจาก Nominal (±):",
                    min_value=0.0,
                    value=float(ls.get("global_inner_dev", 0.0010)),
                    format="%.5f",
                    step=0.0001
                )
            with sp_c4:
                if st.button("🔄 ใช้ค่า ± Inner นี้กับทุกพอยต์", use_container_width=True):
                    if "loaded_specs" in st.session_state and not st.session_state.loaded_specs.empty:
                        st.session_state.loaded_specs["Inner ± (จาก Nominal)"] = float(global_inner_dev)
                    st.session_state.editor_ver += 1
                    st.rerun()

            spec_records = []
            if "loaded_specs" in st.session_state and not st.session_state.loaded_specs.empty:
                spec_df_base = st.session_state.loaded_specs
            else:
                spec_df_base = pd.DataFrame()

            for y in y_vars:
                l, t, u = parse_spec_from_col(y)
                default_row = {
                    "Point": y,
                    "Nominal (Target)": t,
                    "Inner ± (จาก Nominal)": float(global_inner_dev) if use_inner_spec else 0.0,
                    "USL Outer (แดง)": u,
                    "LSL Outer (แดง)": l
                }
                if not spec_df_base.empty and "Point" in spec_df_base.columns and y in spec_df_base["Point"].values:
                    m_row = spec_df_base[spec_df_base["Point"] == y].iloc[0].to_dict()
                    nom_v = m_row.get("Nominal (Target)", m_row.get("Target (เขียว)", t))
                    if pd.isna(nom_v):
                        nom_v = t
                    inner_dev_v = m_row.get("Inner ± (จาก Nominal)", None)
                    if inner_dev_v is None or pd.isna(inner_dev_v):
                        old_u_in = m_row.get("USL Inner (แดง)", None)
                        if old_u_in is not None and pd.notna(old_u_in):
                            inner_dev_v = round(abs(float(old_u_in) - float(nom_v)), 6)
                        else:
                            inner_dev_v = float(global_inner_dev) if use_inner_spec else 0.0
                    spec_records.append({
                        "Point": y,
                        "Nominal (Target)": float(nom_v),
                        "Inner ± (จาก Nominal)": float(inner_dev_v),
                        "USL Outer (แดง)": m_row.get("USL Outer (แดง)", u),
                        "LSL Outer (แดง)": m_row.get("LSL Outer (แดง)", l)
                    })
                else:
                    spec_records.append(default_row)

            edited_specs = st.data_editor(
                pd.DataFrame(spec_records),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Point": st.column_config.TextColumn("พอยต์ (Graph Variable)", disabled=True),
                    "Nominal (Target)": st.column_config.NumberColumn("Nominal / Target (เขียว)", format="%.5f", step=0.0001),
                    "Inner ± (จาก Nominal)": st.column_config.NumberColumn("Inner ± (เบี่ยงจาก Nominal)", format="%.5f", step=0.0001),
                    "USL Outer (แดง)": st.column_config.NumberColumn("USL Outer (แดง)", format="%.5f", step=0.0001),
                    "LSL Outer (แดง)": st.column_config.NumberColumn("LSL Outer (แดง)", format="%.5f", step=0.0001),
                },
                key=f"spec_editor_{len(y_vars)}_{st.session_state.editor_ver}"
            )
            st.session_state.loaded_specs = edited_specs

        # --- แท็บ 4: สีรายกลุ่ม / ขนาด & กรองแถว ---
        custom_group_colors = {}
        with nb_tab4:
            st1, st2, st3, st4 = st.columns([0.8, 0.8, 1.6, 1.8])
            with st1:
                nb_fill_hex = st.color_picker("สีกล่องหลัก", ls.get("nb_fill_hex", "#3DB7E4"), key="nb_fill2")
            with st2:
                nb_line_hex = st.color_picker("สีเส้นขอบ", ls.get("nb_line_hex", "#4A5568"), key="nb_line2")
            with st3:
                saved_color_col = ls.get("color_by_col", "สีเดียวกันทั้งหมด")
                color_by_col = st.selectbox(
                    "แยกสีกล่องตามกลุ่ม (Legend):",
                    ["สีเดียวกันทั้งหมด"] + group_vars,
                    index=(["สีเดียวกันทั้งหมด"] + group_vars).index(saved_color_col) if saved_color_col in (["สีเดียวกันทั้งหมด"] + group_vars) else 0
                )
            with st4:
                show_mean_symbol = st.checkbox("แสดงจุดค่าเฉลี่ย (Mean ⊕)", value=ls.get("show_mean_symbol", False))
                show_mean_line = st.checkbox("ลากเส้นเชื่อมจุดค่าเฉลี่ย", value=ls.get("show_mean_line", False))
                show_ind_points = st.checkbox("แสดงจุดข้อมูลทั้งหมด (Individual Points)", value=ls.get("show_ind_points", False))

            if color_by_col != "สีเดียวกันทั้งหมด" and color_by_col in edited_df.columns:
                color_keys_ui = custom_orders.get(
                    color_by_col,
                    smart_sort_list([str(v) for v in edited_df[color_by_col].dropna().unique() if str(v).strip() != ""])
                )
                saved_grp_colors = ls.get("group_colors", {})
                with st.container(border=True):
                    ch_l, ch_r = st.columns([3, 1], vertical_alignment="center")
                    with ch_l:
                        st.markdown(f"**🎨 เลือกสีแยกตาม `{color_by_col}` ({len(color_keys_ui)} กลุ่ม):**")
                    with ch_r:
                        if st.button("🔄 รีเซ็ตสีอัตโนมัติ", key="rst_grp_colors", use_container_width=True):
                            for idx_ck, ck in enumerate(color_keys_ui):
                                st.session_state[f"grp_col_pick_{color_by_col}_{ck}_{st.session_state.editor_ver}"] = PALETTE[idx_ck % len(PALETTE)]
                            st.rerun()

                    cols_per_row = 5
                    for row_start in range(0, len(color_keys_ui), cols_per_row):
                        row_keys = color_keys_ui[row_start:row_start + cols_per_row]
                        c_grid = st.columns(cols_per_row)
                        for i_ck, ck in enumerate(row_keys):
                            global_idx = row_start + i_ck
                            def_hex = saved_grp_colors.get(str(ck), PALETTE[global_idx % len(PALETTE)])
                            with c_grid[i_ck]:
                                picked = st.color_picker(
                                    str(ck),
                                    value=def_hex,
                                    key=f"grp_col_pick_{color_by_col}_{ck}_{st.session_state.editor_ver}"
                                )
                                custom_group_colors[str(ck)] = picked

            sl1, sl2, sl3 = st.columns(3)
            with sl1:
                cluster_gap = st.slider("ระยะห่างระหว่างกลุ่มเดือน", 0.0, 1.2, ls.get("cluster_gap", 0.45), 0.05)
            with sl2:
                nb_box_width = st.slider("ความอ้วนของกล่อง", 0.15, 0.85, ls.get("nb_box_width", 0.52), 0.05, key="nb_bw2")
            with sl3:
                nb_chart_h = st.slider("ความสูงของกราฟ (px)", 380, 850, ls.get("nb_chart_h", 520), 20, key="nb_ch2")

            fl1, fl2 = st.columns([1.5, 1.5])
            with fl1:
                max_r = max(1, len(edited_df))
                saved_range = list(ls.get("row_range", [1, max_r]))
                saved_max_r = ls.get("saved_max_r", None)
                # หากเดิมเลือกถึงแถวสุดท้าย (หรือไฟล์เก่าที่มีแถวเพิ่มขึ้น) ให้ขยายช่วงแถวอัตโนมัติ
                if saved_max_r is None:
                    if max_r > saved_range[1]:
                        saved_range[1] = max_r
                elif saved_range[1] >= saved_max_r:
                    saved_range[1] = max_r
                saved_range[0] = max(1, min(saved_range[0], max_r))
                saved_range[1] = max(saved_range[0], min(saved_range[1], max_r))
                row_range = st.slider(
                    "เลือกช่วงแถวข้อมูล (Row #):",
                    1, max_r, tuple(saved_range),
                    key=f"row_range_{st.session_state.editor_ver}_{max_r}"
                )
            with fl2:
                exclude_rows_str = st.text_input("ยกเว้นแถวที่ระบุ (เช่น 2, 5, 8-12):", value=ls.get("exclude_rows_str", ""))

    def parse_excluded_rows(text_str):
        ex = set()
        for part in str(text_str).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                try:
                    a, b = part.split("-", 1)
                    ex.update(range(int(a), int(b) + 1))
                except Exception:
                    pass
            else:
                try:
                    ex.add(int(part))
                except Exception:
                    pass
        return ex

    work_df = edited_df.copy()
    work_df["Row_ID"] = work_df.index
    ex_set = parse_excluded_rows(exclude_rows_str)
    work_df = work_df[(work_df["Row_ID"] >= row_range[0]) & (work_df["Row_ID"] <= row_range[1])]
    if ex_set:
        work_df = work_df[~work_df["Row_ID"].isin(ex_set)]
    for gv, allowed_order in custom_orders.items():
        if gv in work_df.columns and allowed_order:
            work_df = work_df[work_df[gv].astype(str).isin(allowed_order)]

    def build_minitab_normal_boxplot(df_sub, y_list, grp_list, title_suffix=""):
        records = []
        for y_col in y_list:
            if y_col not in df_sub.columns:
                continue
            s_num = pd.to_numeric(df_sub[y_col], errors="coerce")
            for idx_row, val in s_num.items():
                if pd.isna(val):
                    continue
                rec = {"Row_ID": int(df_sub.loc[idx_row, "Row_ID"]), "Y_Name": str(y_col), "Value": float(val)}
                for g_col in grp_list:
                    raw_g = df_sub.loc[idx_row, g_col] if g_col in df_sub.columns else "-"
                    rec[g_col] = "-" if pd.isna(raw_g) or str(raw_g).strip() == "" else str(raw_g)
                records.append(rec)

        long_df = pd.DataFrame(records)
        if long_df.empty:
            return None, pd.DataFrame()

        hierarchy_cols = ["Y_Name"] + list(grp_list) if len(y_list) > 1 and grp_list else (["Y_Name"] if len(y_list) > 1 else (list(grp_list) if grp_list else ["Y_Name"]))

        unique_combos_df = long_df[hierarchy_cols].drop_duplicates().copy()
        sort_key_cols = []
        for i_h, h_col in enumerate(hierarchy_cols):
            k_col = f"_sort_k_{i_h}"
            sort_key_cols.append(k_col)
            if h_col == "Y_Name":
                order_map = {name: idx for idx, name in enumerate(y_list)}
                unique_combos_df[k_col] = unique_combos_df[h_col].map(lambda x: order_map.get(x, 9999))
            elif h_col in custom_orders and custom_orders[h_col]:
                order_map = {str(name): idx for idx, name in enumerate(custom_orders[h_col])}
                unique_combos_df[k_col] = unique_combos_df[h_col].map(lambda x: order_map.get(str(x), 9999))
            else:
                unique_combos_df[k_col] = unique_combos_df[h_col].map(smart_sort_key)

        unique_combos_df = unique_combos_df.sort_values(by=sort_key_cols).drop(columns=sort_key_cols).reset_index(drop=True)
        combos = [tuple(r) for r in unique_combos_df.to_numpy()]
        n_positions = len(combos)
        n_levels = len(hierarchy_cols)

        x_coords = []
        cur_x = 0.0
        for i, c in enumerate(combos):
            if i > 0:
                if n_levels > 1 and c[:-1] != combos[i - 1][:-1]:
                    cur_x += 1.0 + cluster_gap
                else:
                    cur_x += 1.0
            x_coords.append(cur_x)

        fig = go.Figure()

        if color_by_col == "สีเดียวกันทั้งหมด":
            color_keys = ["All"]
        elif color_by_col in long_df.columns:
            color_keys = custom_orders.get(color_by_col, list(dict.fromkeys(long_df[color_by_col].tolist())))
        else:
            color_keys = ["All"]

        color_map = {}
        for i, ck in enumerate(color_keys):
            ck_str = str(ck)
            if color_by_col == "สีเดียวกันทั้งหมด":
                color_map[ck_str] = hex_to_rgba(nb_fill_hex, 0.90)
            else:
                chosen_hex = custom_group_colors.get(ck_str, PALETTE[i % len(PALETTE)])
                color_map[ck_str] = hex_to_rgba(chosen_hex, 0.90)

        mean_x, mean_y = [], []
        summary_rows = []
        shown_legends = set()

        for pos_idx, combo in enumerate(combos):
            x_pos = x_coords[pos_idx]
            mask = pd.Series(True, index=long_df.index)
            for col_h, val_h in zip(hierarchy_cols, combo):
                mask &= (long_df[col_h] == val_h)
            sub = long_df[mask]
            if sub.empty:
                continue

            vals = sub["Value"].values
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            iqr = q3 - q1
            mean_v, sd_v = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            mean_x.append(x_pos)
            mean_y.append(mean_v)

            grp_label = " | ".join(f"{h}={v}" for h, v in zip(hierarchy_cols, combo))
            summary_rows.append({
                "Point": y_list[0] if len(y_list) == 1 else sub["Y_Name"].iloc[0],
                "Group": grp_label, "N": len(vals), "Mean": round(mean_v, 5), "StDev": round(sd_v, 6),
                "Min": round(float(np.min(vals)), 5), "Q1": round(float(q1), 5),
                "Median": round(float(med), 5), "Q3": round(float(q3), 5),
                "Max": round(float(np.max(vals)), 5), "IQR": round(float(iqr), 5)
            })

            ck = "All" if color_by_col == "สีเดียวกันทั้งหมด" else str(sub[color_by_col].iloc[0])
            show_leg = (color_by_col != "สีเดียวกันทั้งหมด") and (ck not in shown_legends)
            if show_leg:
                shown_legends.add(ck)

            hover_str = f"<b>Row #: %{{customdata}}</b><br>Group: {grp_label}<br>Value: %{{y:.5f}}<extra></extra>"

            fig.add_trace(go.Box(
                x=[x_pos] * len(sub),
                y=sub["Value"],
                name=str(ck),
                legendgroup=str(ck),
                showlegend=show_leg,
                width=nb_box_width,
                whiskerwidth=0,
                boxpoints="all" if show_ind_points else "outliers",
                jitter=0.25 if show_ind_points else 0,
                pointpos=0,
                customdata=sub["Row_ID"],
                hovertemplate=hover_str,
                fillcolor=color_map.get(ck, hex_to_rgba(nb_fill_hex, 0.90)),
                line=dict(color=nb_line_hex, width=1.2),
                marker=dict(
                    color="#1F3E7A" if show_ind_points else "#B22222",
                    size=5 if show_ind_points else 6,
                    symbol="circle" if show_ind_points else "asterisk"
                )
            ))

        if show_mean_symbol and mean_x:
            mode_str = "lines+markers" if (show_mean_line and len(mean_x) > 1) else "markers"
            fig.add_trace(go.Scatter(
                x=mean_x, y=mean_y, mode=mode_str, name="Mean",
                line=dict(color="#2B4C7E", width=1.1, dash="dot"),
                marker=dict(symbol="circle-cross", size=8, color="white", line=dict(color="#2B4C7E", width=1.5)),
                hovertemplate="<b>Mean</b>: %{y:.5f}<extra></extra>", showlegend=False
            ))

        y_min, y_max = float(long_df["Value"].min()), float(long_df["Value"].max())
        spec_margin_r = 45

        current_y_name = y_list[0] if len(y_list) == 1 else None
        if show_spec_nb and current_y_name and edited_specs is not None:
            spec_row = edited_specs[edited_specs["Point"] == current_y_name]
            if not spec_row.empty:
                s_dict = spec_row.iloc[0].to_dict()
                nom_val = s_dict.get("Nominal (Target)")
                dev_val = s_dict.get("Inner ± (จาก Nominal)")
                u_outer = s_dict.get("USL Outer (แดง)")
                l_outer = s_dict.get("LSL Outer (แดง)")

                lines_to_draw = []
                if pd.notna(u_outer) and u_outer != "":
                    lines_to_draw.append((float(u_outer), "#B22222"))
                if pd.notna(nom_val) and nom_val != "":
                    nom_f = float(nom_val)
                    lines_to_draw.append((nom_f, "#2E8B57"))
                    if use_inner_spec and pd.notna(dev_val) and str(dev_val) != "" and float(dev_val) > 0:
                        dev_f = abs(float(dev_val))
                        lines_to_draw.append((round(nom_f + dev_f, 6), "#B22222"))
                        lines_to_draw.append((round(nom_f - dev_f, 6), "#B22222"))
                if pd.notna(l_outer) and l_outer != "":
                    lines_to_draw.append((float(l_outer), "#B22222"))

                if lines_to_draw:
                    for val, color in lines_to_draw:
                        fig.add_hline(y=val, line_dash="4px,3px", line_color=color, line_width=1.3)
                        fig.add_annotation(
                            x=1.012, y=val, xref="paper", yref="y",
                            text=f"<b>{val:.4f}</b>", showarrow=False,
                            xanchor="left", yanchor="middle",
                            font=dict(color=color, size=13, family="Arial, sans-serif")
                        )
                        y_min = min(y_min, val)
                        y_max = max(y_max, val)
                    spec_margin_r = 85

        if color_by_col != "สีเดียวกันทั้งหมด":
            spec_margin_r += 95

        innermost_ticks = [str(c[-1]) for c in combos]
        max_inner_len = max([len(t) for t in innermost_ticks] + [1])
        inner_angle = -45 if (n_levels > 1 or max_inner_len > 4 or n_positions > 6) else 0

        if inner_angle == -45:
            inner_label_px = max(36, int(max_inner_len * 5.8) + 14)
        else:
            inner_label_px = 26

        outer_step_px = 38
        total_bottom_px = inner_label_px + (n_levels - 1) * outer_step_px + 28
        plot_h_px = max(200, nb_chart_h - 52 - total_bottom_px)

        if n_levels == 1:
            col_label = hierarchy_cols[0]
            disp_name = "" if col_label == "Y_Name" else col_label
            if disp_name:
                y_title_paper = -(inner_label_px + 12) / plot_h_px
                fig.add_annotation(
                    x=0.5, y=y_title_paper, xref="paper", yref="paper",
                    text=f"<b>{disp_name}</b>", showarrow=False,
                    xanchor="center", yanchor="top",
                    font=dict(size=13, color="#222222", family="Arial, sans-serif")
                )
        else:
            for lvl_idx in range(n_levels):
                col_label = hierarchy_cols[lvl_idx]
                disp_name = "Variable" if col_label == "Y_Name" else col_label

                if lvl_idx == n_levels - 1:
                    y_px_down = inner_label_px * 0.55
                else:
                    depth_from_inner = (n_levels - 1) - lvl_idx
                    y_px_down = inner_label_px + (depth_from_inner - 1) * outer_step_px + 18

                y_pos_paper = -y_px_down / plot_h_px

                fig.add_annotation(
                    x=-0.02, y=y_pos_paper, xref="paper", yref="paper",
                    text=f"<b>{disp_name}</b>", showarrow=False,
                    xanchor="right", yanchor="middle",
                    font=dict(size=13, color="#222222", family="Arial, sans-serif")
                )

                if lvl_idx < n_levels - 1:
                    run_start = 0
                    for i in range(1, n_positions + 1):
                        is_end = (i == n_positions) or (combos[i][:lvl_idx + 1] != combos[run_start][:lvl_idx + 1])
                        if is_end:
                            run_end = i - 1
                            mid_x = (x_coords[run_start] + x_coords[run_end]) / 2.0
                            val_text = str(combos[run_start][lvl_idx])

                            tick_top_paper = -(y_px_down - 13) / plot_h_px
                            tick_bot_paper = -(y_px_down - 8) / plot_h_px
                            fig.add_shape(
                                type="line", xref="x", yref="paper",
                                x0=mid_x, x1=mid_x, y0=tick_top_paper, y1=tick_bot_paper,
                                line=dict(color="#666666", width=1)
                            )

                            fig.add_annotation(
                                x=mid_x, y=y_pos_paper, xref="x", yref="paper",
                                text=f"<b>{val_text}</b>", showarrow=False,
                                textangle=-45, xanchor="center", yanchor="middle",
                                font=dict(size=12, color="#222222", family="Arial, sans-serif")
                            )
                            run_start = i

        span = y_max - y_min if y_max > y_min else 0.003
        chart_title = f"Boxplot of {', '.join(y_list)}" + (f" ({title_suffix})" if title_suffix else "")
        max_x_coord = x_coords[-1] if x_coords else 0.0

        fig.update_layout(
            title=dict(text=f"<b>{chart_title}</b>", x=0.5, xanchor="center", font=dict(size=18, color="#222222", family="Arial, sans-serif")),
            yaxis_title=dict(text=y_list[0] if len(y_list) == 1 else "Data", font=dict(size=14, color="#333333", family="Arial, sans-serif")),
            yaxis=dict(
                range=[y_min - span * 0.10, y_max + span * 0.10],
                tickformat=".4f", gridcolor="#E5E5E5", zeroline=False,
                ticks="outside", ticklen=4, tickcolor="#888888",
                tickfont=dict(size=12, color="#222222", family="Arial, sans-serif")
            ),
            xaxis=dict(
                tickmode="array", tickvals=x_coords, ticktext=innermost_ticks,
                range=[-0.65, max(0.65, max_x_coord + 0.65)],
                showgrid=False, ticks="outside", ticklen=4, tickcolor="#888888",
                tickangle=inner_angle,
                tickfont=dict(size=12, color="#222222", family="Arial, sans-serif")
            ),
            plot_bgcolor="white", paper_bgcolor="#F2F4F7",
            height=nb_chart_h, margin=dict(l=85, r=spec_margin_r, t=52, b=total_bottom_px),
            legend=dict(
                title=dict(text=f"<b>{color_by_col}</b>" if color_by_col != "สีเดียวกันทั้งหมด" else ""),
                orientation="v", y=1, x=1.08 if show_spec_nb else 1.02,
                xanchor="left", yanchor="top",
                bgcolor="white", bordercolor="#CCCCCC", borderwidth=1,
                font=dict(size=12, family="Arial, sans-serif")
            )
        )
        fig.update_xaxes(showline=True, linewidth=1, linecolor="#888888", mirror=True)
        fig.update_yaxes(showline=True, linewidth=1, linecolor="#888888", mirror=True)
        return fig, pd.DataFrame(summary_rows)

    generated_charts = []
    all_summaries = []

    if y_vars:
        if split_by_col != "ไม่แยกเพิ่ม" and split_by_col in work_df.columns:
            panel_groups = list(work_df.groupby(split_by_col, sort=False))
        else:
            panel_groups = [(None, work_df)]

        for p_val, p_df in panel_groups:
            p_suffix = f"{split_by_col} = {p_val}" if p_val is not None else ""
            if len(y_vars) > 1 and "แยกกราฟคนละใบ" in multi_y_display:
                for y_single in y_vars:
                    fig_nb, sum_df = build_minitab_normal_boxplot(p_df, [y_single], group_vars, p_suffix)
                    if fig_nb is not None:
                        tag = f"{y_single}" + (f"_{p_val}" if p_val is not None else "")
                        generated_charts.append((tag, fig_nb))
                        if not sum_df.empty:
                            all_summaries.append(sum_df)
            else:
                fig_nb, sum_df = build_minitab_normal_boxplot(p_df, y_vars, group_vars, p_suffix)
                if fig_nb is not None:
                    tag = "_".join(y_vars[:3]) + (f"_{p_val}" if p_val is not None else "")
                    generated_charts.append((tag, fig_nb))
                    if not sum_df.empty:
                        all_summaries.append(sum_df)

    def to_excel_nb(df):
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, index=True, sheet_name='Adjusted_Data')
            settings_json = json.dumps({
                "plot_scope_idx": 0 if "หลายพอยต์" in plot_scope else 1,
                "nb_y_vars": y_vars,
                "known_cols": all_cols,
                "group_vars": group_vars,
                "custom_orders": custom_orders,
                "hidden_orders": hidden_orders,
                "show_spec_nb": show_spec_nb,
                "use_inner_spec": use_inner_spec,
                "global_inner_dev": global_inner_dev,
                "multi_y_display_idx": 0 if "แยกกราฟคนละใบ" in multi_y_display else 1,
                "panel_cols_count_idx": 0 if panel_cols_count == 1 else 1,
                "split_by_col": split_by_col,
                "row_range": list(row_range),
                "saved_max_r": max_r,
                "exclude_rows_str": exclude_rows_str,
                "nb_fill_hex": nb_fill_hex,
                "nb_line_hex": nb_line_hex,
                "color_by_col": color_by_col,
                "group_colors": custom_group_colors,
                "show_mean_symbol": show_mean_symbol,
                "show_mean_line": show_mean_line,
                "show_ind_points": show_ind_points,
                "cluster_gap": cluster_gap,
                "nb_box_width": nb_box_width,
                "nb_chart_h": nb_chart_h,
                "spec_table": edited_specs.to_dict(orient="records") if edited_specs is not None else []
            })
            pd.DataFrame({"Config_JSON": [settings_json]}).to_excel(writer, index=False, sheet_name="Settings")
        return output.getvalue()

    with nb_tab5:
        sv_c1, sv_c2 = st.columns([1.2, 2.3], gap="large")
        with sv_c1:
            st.markdown("##### 💾 บันทึกไฟล์ข้อมูลพร้อม Setting")
            st.download_button(
                label="💾 เซฟตาราง + การตั้งค่า (.xlsx)",
                data=to_excel_nb(edited_df),
                file_name="Normal_Boxplot_data.xlsx",
                use_container_width=True
            )
        with sv_c2:
            st.markdown(f"##### 🖼️ ดาวน์โหลดรูปกราฟทั้งหมด ({len(generated_charts)} กราฟ)")
            ez1, ez2, ez3 = st.columns([1, 1, 1.5], vertical_alignment="bottom")
            with ez1:
                nb_exp_w = st.number_input("กว้าง (px)", min_value=400, max_value=2000, value=780, step=50, key="nb_w")
            with ez2:
                nb_exp_h = st.number_input("สูง (px)", min_value=350, max_value=1400, value=int(nb_chart_h), step=20, key="nb_h")
            with ez3:
                if st.button("🖼️ สร้างไฟล์ ZIP", type="primary", use_container_width=True):
                    if not generated_charts:
                        st.warning("ยังไม่มีกราฟให้ดาวน์โหลด")
                    else:
                        try:
                            with st.spinner(f"กำลังสร้างรูป {len(generated_charts)} กราฟ..."):
                                buf_nb = BytesIO()
                                with zipfile.ZipFile(buf_nb, "w", zipfile.ZIP_DEFLATED) as zf:
                                    for idx_f, (t_name, f_obj) in enumerate(generated_charts, 1):
                                        safe_n = re.sub(r"[^0-9A-Za-z._-]+", "_", str(t_name)).strip("_")
                                        img_bytes = f_obj.to_image(format="png", width=int(nb_exp_w), height=int(nb_exp_h), scale=2)
                                        zf.writestr(f"{idx_f:02d}_{safe_n}_boxplot.png", img_bytes)
                                st.session_state.nb_export_zip = buf_nb.getvalue()
                        except Exception as e:
                            st.session_state.pop("nb_export_zip", None)
                            st.error(f"สร้างรูปไม่สำเร็จ: {e}")

            if "nb_export_zip" in st.session_state:
                st.download_button("⬇️ ดาวน์โหลดกราฟ (.zip)", data=st.session_state.nb_export_zip, file_name="normal_boxplots.zip", mime="application/zip", use_container_width=True)

    if not y_vars:
        st.warning("กรุณาเลือกพอยต์ (Y) อย่างน้อย 1 คอลัมน์ในแท็บ '1. พอยต์ & กลุ่ม'")
    elif not generated_charts:
        st.warning("ไม่มีข้อมูลตัวเลขในคอลัมน์ที่เลือกสำหรับการวาด Boxplot")
    else:
        if len(generated_charts) == 1 and panel_cols_count == 1:
            c_l, c_m, c_r = st.columns([0.15, 3.7, 0.15])
            with c_m:
                st.plotly_chart(generated_charts[0][1], use_container_width=True)
        else:
            cols_ui = st.columns(panel_cols_count)
            for idx_c, (tag_name, fig_obj) in enumerate(generated_charts):
                with cols_ui[idx_c % panel_cols_count]:
                    st.plotly_chart(fig_obj, use_container_width=True)

        if all_summaries:
            with st.expander("📊 ตารางสรุปค่าสถิติตามกลุ่ม (Descriptive Statistics)", expanded=False):
                full_sum_df = pd.concat(all_summaries, ignore_index=True)
                st.dataframe(full_sum_df, use_container_width=True, hide_index=True)
