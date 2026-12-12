"""回転と切り抜きは表示用。測定や履歴には元の画像を渡す。"""
import numpy as np
import streamlit as st


def render_preview_tools(rgb, key):
    with st.expander('写真の拡大・回転・トリミング'):
        st.caption('回転や切り抜きはプレビューにだけ反映されます。')
        angle = st.selectbox('右に回転', [0, 90, 180, 270], format_func=lambda value: f'{value}°',
                             key=f'{key}_rotation')
        if st.checkbox('表示範囲を調整する', key=f'{key}_crop'):
            left, right = st.slider('左右の表示範囲（%）', 0, 100, (0, 100), key=f'{key}_horizontal')
            top, bottom = st.slider('上下の表示範囲（%）', 0, 100, (0, 100), key=f'{key}_vertical')
        else:
            left, right, top, bottom = 0, 100, 0, 100
        if st.button('拡大して見る', key=f'{key}_enlarge'):
            preview = adjusted_preview(rgb, angle, (left, top, right, bottom))
            _show_enlarged(preview)


def adjusted_preview(rgb, angle, bounds):
    left, top, right, bottom = bounds
    height, width = rgb.shape[:2]
    x, y = min(left * width // 100, width - 1), min(top * height // 100, height - 1)
    return np.rot90(rgb[y:max(y + 1, bottom * height // 100),
                        x:max(x + 1, right * width // 100)], -(angle // 90))


@st.dialog('写真を拡大表示', width='large')
def _show_enlarged(preview):
    st.image(preview, width='stretch')
