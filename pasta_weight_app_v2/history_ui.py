"""Photo cards, details and audited history actions."""
from pathlib import Path
import sqlite3
import pandas as pd
import streamlit as st
from storage import DEFAULT_DB, list_measurements
from history_actions import change_measurement
from ui_shell import approximate_weight_label, empty_state
from sheetless_area import ESTIMATOR as AREA_ESTIMATOR


def _photo_estimate(row):
    original = row.get('image_estimated_g')
    return original if original is not None else row['estimated_g']


def measurement_card(row, db_path=DEFAULT_DB, *, compact=False):
    photo_estimate = _photo_estimate(row)
    with st.container(border=True,key=f"card_history_{row['id']}"):
        left,right=st.columns([1,3])
        path=Path(db_path).parent/'photos'/Path(row.get('image_filename') or '').name
        with left:
            if path.is_file():st.image(str(path),width='stretch')
        with right:
            st.caption(row['created_at'])
            st.markdown(f"**{row['product_name']}**")
            weight=row['actual_g'] if row['estimator']=='manual_weight' else row['estimated_g']
            calories=f"{row['kcal']:.0f} kcal" if row['kcal'] is not None else '栄養未計算'
            if row['estimator'] == AREA_ESTIMATOR:
                if row['actual_g'] is not None:
                    st.markdown(f"### 実測 {row['actual_g']:g} g · {calories}")
                    st.caption(f'写真を読み込んだときの推定は約{photo_estimate:.1f} gです。')
                    if weight != photo_estimate:
                        st.caption(f'修正した概算 約{weight:.1f} g')
                else:
                    st.markdown(f"### {approximate_weight_label(weight)} · {calories}")
                    if weight == photo_estimate:
                        st.caption('写真から見積もった重さです。')
                    else:
                        st.caption(f'記録時に重さを修正しました。編集前の推定は約{photo_estimate:.1f} gです。')
            else:
                st.markdown(f"### {weight:.1f} g · {calories}")
            if row['estimator']=='manual_weight':st.caption('はかりで測った重さです。')
            tags=[]
            if row['actual_g'] is not None and row['estimator'] not in (AREA_ESTIMATOR, 'manual_weight'):
                tags.append(f"はかりでの実測 {row['actual_g']:.1f} g")
            if row['estimator']=='manual_count':tags.append('本数を手動修正')
            if row['source_kind'] == 'synthetic': tags.append('CGのサンプル')
            elif row['source_kind'] != 'real': tags.append('写真の出典は未確認')
            if row['actual_g'] is None and row['estimator'] != AREA_ESTIMATOR:
                tags.append('推定値')
            if tags:
                st.caption(' / '.join(tags))
        if compact:return
        with st.expander('測定の詳細と実測の記録'):
            if path.is_file():st.image(str(path),caption='保存した写真',width='stretch')
            if st.session_state.get('_app_admin'):
                st.write(f"撮影状態：{row['mode']} / 使用方式：{row['estimator']}")
            if row['estimator'] == 'a4_area_calibrated':
                st.caption('A4を用いた面積換算（検証中）')
            if row['estimator'] == 'manual_weight':
                st.caption('重さを変更すると、この記録の栄養も再計算します。')
            else:
                st.caption('はかりで測った重さを追加できます。写真の推定値と保存時の栄養は残り、次の料理計算には実測値を使います。')
            if row['actual_g'] is not None and photo_estimate is not None:
                st.write(f"編集前の推定と実測の差 {abs(photo_estimate - row['actual_g']):.1f} g")
            with st.form(f"edit_history_{row['id']}"):
                actual=st.number_input('はかりで測った重さ（g）',min_value=.1,value=float(row['actual_g']) if row['actual_g'] is not None else None,key=f"actual_{row['id']}")
                if st.form_submit_button('実測値を保存する'):
                    try:
                        if actual is None:
                            raise ValueError('はかりで測った重さを入力してください。')
                        change_measurement(row['id'],actual_g=actual,db_path=db_path)
                        st.session_state['history_feedback']='はかりで測った重さを保存しました。'
                        st.rerun()
                    except ValueError as exc:st.error(str(exc))
                    except (OSError, sqlite3.Error):
                        st.error('実測値を保存できませんでした。少し待ってから、もう一度保存してください。')
            confirm=st.checkbox('この履歴を一覧から削除する',key=f"delete_confirm_{row['id']}")
            if st.button('一覧から削除する',disabled=not confirm,key=f"delete_{row['id']}"):
                try:
                    change_measurement(row['id'],archive=True,db_path=db_path)
                    st.session_state['history_feedback']='測定履歴の一覧から削除しました。'
                    st.rerun()
                except ValueError as exc:st.error(str(exc))
                except (OSError, sqlite3.Error):
                    st.error('履歴を削除できませんでした。少し待ってから、もう一度お試しください。')


def render_history(db_path=DEFAULT_DB):
    st.title('乾麺の測定履歴')
    if st.session_state.get('history_feedback'):st.success(st.session_state.pop('history_feedback'))
    try:
        rows = [row for row in list_measurements(db_path, include_image_estimate=True)
                if st.session_state.get('_app_admin') or row['source_kind'] != 'synthetic']
    except (OSError, sqlite3.Error):
        st.error('測定履歴を読み込めませんでした。少し待ってから読み込み直してください。')
        if st.button('もう一度読み込む', key='history_retry'):
            st.rerun()
        return
    if not rows:
        empty_state('乾麺の記録はまだありません', 'ホームでパスタの重さを測り、結果を保存するとここに表示されます。')
        return
    search=st.text_input('測定履歴を検索',key='history_search',placeholder='製品名や日付で探す')
    matches=[r for r in rows if search.strip().casefold() in ' '.join(str(r[k] or '') for k in ('product_name','created_at','estimator')).casefold()]
    if not matches:
        st.info('一致する履歴はありません。別の製品名や日付で検索してください。')
        return
    last_page=max(1,(len(matches)+9)//10)
    if st.session_state.get('history_page',1)>last_page:
        st.session_state['history_page']=last_page
    page=st.number_input('ページ',min_value=1,max_value=last_page,value=1,key='history_page')
    for row in matches[(page-1)*10:page*10]:measurement_card(row,db_path)
    if not st.session_state.get('_app_admin'):
        return
    with st.expander('誤差の集計・一覧データ'):
        frame=pd.DataFrame(matches)
        frame['photo_estimate_g'] = [_photo_estimate(row) for row in matches]
        shown=frame.copy()
        shown.loc[shown.estimator.str.startswith('ridge:') | (shown.estimator == AREA_ESTIMATOR), 'detected_count'] = None
        st.dataframe(shown[['created_at','product_name','mode','detected_count','estimated_g','photo_estimate_g','actual_g','kcal','estimator','source_kind']],
                     column_config={'estimated_g': '記録した推定・概算 (g)', 'photo_estimate_g': '編集前の推定 (g)'},
                     hide_index=True, width='stretch')
        measured=frame[(frame.source_kind=='real') & (frame.actual_g>0) & frame.photo_estimate_g.notna()].copy()
        if len(measured):
            measured['absolute_error_g']=(measured.photo_estimate_g-measured.actual_g).abs()
            measured['absolute_percentage_error']=measured.absolute_error_g/measured.actual_g*100
            st.metric('実写・実測値がある履歴のMAE',f'{measured.absolute_error_g.mean():.2f} g')
            st.dataframe(measured.groupby(['mode','estimator']).agg(件数=('id','count'),MAE_g=('absolute_error_g','mean'),最大誤差_g=('absolute_error_g','max'),MAPE_percent=('absolute_percentage_error','mean')).reset_index(),hide_index=True)
            st.caption('保存された推定成功分の参考値です。独立評価の精度ではありません。')
