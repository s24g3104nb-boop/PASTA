"""Pasta Lens の一般利用者向け起動ファイル。"""
import streamlit as st
from app_runtime import render_application

st.set_page_config(page_title='Pasta Lens', page_icon='🍝', layout='centered')
render_application()
