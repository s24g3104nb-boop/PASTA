"""Pasta Lens theme tokens shared by the app, palette swatches and camera."""
import streamlit as st

AUTO = '端末に合わせる'
# Background, card, accent, text, accent text.
PALETTES = {
    'ライト': ('#F7F6EF', '#FFFDF9', '#4C6746', '#25332B', '#FFFFFF'),
    'ダーク': ('#191D23', '#262C34', '#9BBD9B', '#F1F3F5', '#19281C'),
    'セージグリーン': ('#E3EBDF', '#F6FBF4', '#446A49', '#26342A', '#FFFFFF'),
    'オーシャンブルー': ('#E1EFFB', '#F5FAFF', '#2E6393', '#1E3549', '#FFFFFF'),
    'ラベンダー': ('#EEE5FA', '#FCF8FF', '#725099', '#392B4B', '#FFFFFF'),
    'ピーチピンク': ('#FBE5E3', '#FFF6F4', '#944D54', '#4C2B31', '#FFFFFF'),
    'レモンイエロー': ('#FFF1C8', '#FFFAEA', '#785A12', '#463619', '#FFFFFF'),
    'トマトレッド': ('#F6DFD8', '#FFF5F1', '#9C3D32', '#492C25', '#FFFFFF'),
    'カラフル': ('#F1E9FC', '#FFFCFF', '#6450A4', '#392C50', '#FFFFFF'),
}
APPEARANCES = [AUTO, *PALETTES]


def _palette():
    return PALETTES.get(st.session_state.get('theme_preference'))


def apply_appearance():
    palette = _palette()
    if palette is None:
        return 'auto'
    bg, card, accent, text, ink = palette
    scheme = 'dark' if st.session_state.get('theme_preference') == 'ダーク' else 'light'
    st.html(f"""<style>
    :root:has(.pl-theme-selected) {{
        --pl-bg:{bg}; --pl-card:{card}; --pl-orange:{accent}; --pl-green:{accent};
        --pl-text:{text}; --pl-on-accent:{ink};
        --pl-muted:color-mix(in srgb,{text} 85%,{card});
        --pl-line:color-mix(in srgb,{accent} 42%,{card});
        --pl-sage:color-mix(in srgb,{accent} 15%,{card});
        --pl-focus:{accent}; color-scheme:{scheme};
    }}
    </style>""")
    return 'selected ' + ('pl-theme-dark' if scheme == 'dark' else
                           'pl-theme-colorful' if st.session_state.get('theme_preference') == 'カラフル' else '')


def camera_colors():
    palette = _palette()
    if palette is None:
        return {}
    _, _, accent, text, ink = palette
    return dict(accent=accent, text=text, ink=ink)


def preview_palettes():
    cards = ''.join(
        f'<li><span style="background:{bg};color:{accent}">●</span>{name}</li>'
        for name, (bg, _, accent, _, _) in PALETTES.items())
    st.html(f'<ul class="pl-swatches" aria-label="テーマのプレビュー">{cards}</ul>')
