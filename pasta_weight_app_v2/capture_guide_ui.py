"""A4シートを使う比較実験の撮影手順。"""
from pathlib import Path
import streamlit as st


def render_sheet_guide():
    st.markdown(
        '1. A4の用紙に倍率100%で印刷します。「用紙に合わせる」はオフにします。\n'
        '2. 定規で確認線を測り、100 mmあることを確かめます。\n'
        '3. 紙を平らな台に置き、乾麺を重ねずに広げます。\n'
        '4. 四隅のマーカーと麺の両端が入るよう、真上から撮ります。'
    )
    st.caption('反射や影を避けてください。麺を一層に広げきれないときは、はかりで重さを測ります。')
    pdf=Path(__file__).resolve().parents[1]/'docs/assets/capture_sheet/Pasta_Lens_A4_reference_v1.pdf'
    if pdf.is_file():
        st.download_button('A4撮影補助シートをダウンロード',pdf.read_bytes(),file_name=pdf.name,mime='application/pdf',key='sheet_guide_download')
