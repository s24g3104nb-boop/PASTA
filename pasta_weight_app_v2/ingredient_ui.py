"""One ingredient at a time, without a horizontally scrolling mobile table."""
import pandas as pd
import streamlit as st
from cooking import Ingredient

FIELDS=('amount_g','kcal_100','protein_100','fat_100','carb_100')
LABELS=('使った量（g）','カロリー（kcal）','たんぱく質（g）','脂質（g）','炭水化物（g）')


def render_ingredients(initial_rows, key, *, rows=None):
    show_origins = rows is not None
    if rows is None:
        state_key = key + '_cards'
        if state_key not in st.session_state:
            st.session_state[state_key] = [dict(row) for row in initial_rows]
        rows = st.session_state[state_key]
    for i,row in enumerate(rows):
        with st.container(border=True,key=f"card_ingredient_{key}_{i}"):
            st.write(f"{row['name']} · **{row['amount_g']:g} g**")
            source = ''
            if show_origins:
                source = ' · 標準レシピの参考値' if row in initial_rows else ' · 手入力'
            st.caption(f"{row['amount_g']*row['kcal_100']/100:.1f} kcal{source}")
            c1,c2=st.columns(2)
            if c1.button('編集',key=f'{key}_edit_{i}',width='stretch'):
                st.session_state[key+'_editing']=i
                st.rerun()
            if c2.button('材料から外す',key=f'{key}_remove_{i}',width='stretch'):
                rows.pop(i)
                st.session_state.pop(key+'_editing',None)
                st.rerun()
    editing=st.session_state.get(key+'_editing')
    current=rows[editing] if editing is not None and editing<len(rows) else {}
    revision=st.session_state.get(key+'_revision',0)
    with st.expander('食材を編集' if current else '食材を1つ追加',expanded=bool(current) or not rows):
        with st.form(f'{key}_ingredient_{editing}_{revision}',clear_on_submit=False):
            name=st.text_input('食材名',value=current.get('name',''),placeholder='例：トマトソース')
            values = []
            for field, label in zip(FIELDS, LABELS):
                if field == 'kcal_100':
                    st.caption('ここからは商品ラベルの100 gあたりの栄養表示を入力してください。0は表示が0のときだけ使います。')
                values.append(st.number_input(label, min_value=0., value=float(current[field]) if field in current else None, step=.1))
            submitted=st.form_submit_button('変更を反映する' if current else '材料に追加する',type='primary')
        if submitted:
            try:
                row=dict(name=name,**dict(zip(FIELDS,values)))
                Ingredient(**row).nutrition()
                if current:rows[editing]=row
                else:rows.append(row)
                st.session_state.pop(key+'_editing',None)
                st.session_state[key+'_revision']=revision+1
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
            except TypeError:
                st.error('食材名、使った量、100 gあたりの栄養表示を確認してください。')
    return pd.DataFrame(rows,columns=['name',*FIELDS])
