"""管理者が学習データを登録し、バックグラウンドでCPU学習を実行する画面。"""
from __future__ import annotations

import sqlite3

import pandas as pd
import streamlit as st

from storage import DEFAULT_DB, init_db, list_products
from training_data import (delete_sample, init_training_db, list_samples,
                           register_sample, update_sample)
from training_manager import (activate_model, get_active_model, init_training_manager,
                              list_jobs, list_models, start_training,deactivate_model)
from photo_intake_ui import render_photo_intake


def _fields(prefix, products, current=None):
    current = current or {}
    product_names = {str(p['id']): p['name'] for p in products}
    if current.get('product_id') and current['product_id'] not in product_names:
        product_names[current['product_id']] = current['product_id']
    options = list(product_names)
    selected_product = current.get('product_id')
    product_id = st.selectbox(
        '製品・銘柄', options, index=options.index(selected_product) if selected_product in options else 0,
        format_func=lambda key: product_names[key], key=f'{prefix}_product')
    if product_names[product_id].startswith('デモ用'):
        st.warning('この製品にはデモ用の値が入っています。実写を登録する前に、設定の「製品・校正」で撮影した製品を登録してください。')
    actual = st.number_input('はかりで測った乾麺の重さ（g）', min_value=0.001,
                             value=float(current['actual_weight_g']) if current else None,
                             step=0.1, key=f'{prefix}_weight',
                             help='学習の正解値に使います。はかりの表示を入力してください。')
    modes = ['spread', 'bundle_end', 'bundle_side']
    mode = st.selectbox('撮影状態', modes,
                        index=modes.index(current['mode']) if current.get('mode') in modes else 0,
                        format_func=lambda value: {'spread': '広げた状態', 'bundle_end': '束の断面',
                                                   'bundle_side': '束の側面・上面（回帰用）'}[value],
                        key=f'{prefix}_mode')
    pasta_type = st.text_input('パスタの種類', value=current.get('pasta_type', ''),
                               placeholder='スパゲッティ', key=f'{prefix}_type')
    thickness = st.number_input('麺の太さ（mm、不明なら空欄）', min_value=0.001,
                                value=current.get('thickness_mm'), step=0.1,
                                key=f'{prefix}_thickness')
    captured = st.text_input('撮影日時（ISO形式、不明なら空欄）',
                             value=current.get('captured_at') or '',
                             placeholder='2026-10-28T12:30:00+09:00', key=f'{prefix}_captured')
    batch = st.text_input('秤量バッチID', value=current.get('batch_id', ''),
                          help='同じ乾麺を繰り返し撮る場合は同じID。重量が同じでも別に量った試料は別IDです。',
                          key=f'{prefix}_batch')
    session = st.text_input('撮影セッションID', value=current.get('session_id', ''),
                            help='同じ撮影セッションの写真は学習用と評価用に分けません。',
                            key=f'{prefix}_session')
    physical = st.text_input('物理試料ID（同じ麺を再計量・追加した写真は同じID）',
                             value=current.get('physical_sample_id',''),key=f'{prefix}_physical')
    source = st.selectbox('画像の由来', ['real', 'synthetic'],
                          index=1 if current.get('source') == 'synthetic' else 0,
                          format_func=lambda value: '実写' if value == 'real' else 'CG・合成画像（テスト専用）',
                          key=f'{prefix}_source')
    lighting = st.text_input('照明条件', value=current.get('lighting', ''), key=f'{prefix}_lighting')
    background = st.text_input('背景', value=current.get('background', ''), key=f'{prefix}_background')
    notes = st.text_area('撮影条件・メモ', value=current.get('notes', ''), key=f'{prefix}_notes')
    parent_id = st.number_input('データ拡張元の登録ID（元画像なら空欄）', min_value=1,
                                value=current.get('parent_sample_id'), step=1,
                                key=f'{prefix}_parent',
                                help='加工・拡張画像は元画像と同じ分割に固定します。')
    return dict(actual_weight_g=actual, mode=mode, product_id=product_id, pasta_type=pasta_type,
                thickness_mm=thickness, captured_at=captured, batch_id=batch, session_id=session,
                physical_sample_id=physical,
                source=source, lighting=lighting, background=background, notes=notes,
                parent_sample_id=parent_id)


def render_training_tab(db_path=DEFAULT_DB):
    init_db(db_path)
    init_training_db(db_path)
    init_training_manager(db_path)
    st.subheader('AI学習管理')
    st.caption('乾麺の写真と実測重量を登録し、CPUで回帰モデルを学習します。')
    st.warning('実写での推定精度は未検証です。5種類の重さで撮った写真だけでは、35 gや75 gなど別の重さでの誤差は分かりません。'
               'この管理画面はローカルで使ってください。')
    with st.expander('受領パッケージ・重量確認・画像検品', expanded=False):
        render_photo_intake(db_path)
    from pasta_weight_app_v2.learning_readiness import readiness
    ready=readiness(db_path)
    if ready['total']:
        st.write('受領写真の学習前点検:',{k:ready[k] for k in ('confirmed_labels','tentative_or_unconfirmed','qc_approved','eligible_images','verified_independent_groups')})
        for reason in ready['blocking_reasons']:st.info(reason)
    products = list_products(db_path)
    with st.expander('写真と実測重量を登録', expanded=False):
        with st.form('training_register'):
            image = st.file_uploader('乾麺の写真（JPEG / PNG）', type=['jpg', 'jpeg', 'png'], key='training_upload')
            metadata = _fields('training_new', products)
            submitted = st.form_submit_button('学習データを登録')
        if submitted:
            try:
                if image is None:
                    raise ValueError('写真をアップロードしてください。')
                ident = register_sample(image, metadata, db_path=db_path)
                st.success(f'学習データを登録しました（ID {ident}）。')
            except (ValueError, TypeError, OSError, sqlite3.Error) as exc:
                st.error(f'登録できませんでした: {exc}')
    samples = list_samples(db_path)
    real = [row for row in samples if row['source'] == 'real']
    st.write(f'登録済み {len(samples)}枚 ／ 実写: {len(real)}枚 ／ 合成: {len(samples) - len(real)}枚')
    st.caption(f"実写の秤量バッチ数: {len({r['batch_id'] for r in real})} ／ "
               f"撮影セッション数: {len({r['session_id'] for r in real})}。実際の分割では同一・近似画像も検査します。")
    _render_samples(samples, products, db_path)
    st.divider()
    st.subheader('学習と実行状況')
    st.caption('学習と評価には実写を使います。過去の実験とデータの分割は保存されます。'
               'ここで確認できるのは検証用データ（val）の結果です。最終評価（test）はコマンドラインから実行してください。')
    if len(real) < 5:
        st.info('撮影方法と製品の組み合わせごとに、学習用に独立したグループを3組以上、実測重量を2種類以上そろえてください。'
                '検証と最終評価には、学習用と重ならない写真が必要です。')
    alpha = st.number_input('回帰の正則化係数 alpha', min_value=0.001, value=1.0,
                            step=0.1, key='training_alpha', help='調整はvalだけで行い、testを見て選ばないでください。')
    if st.button('CPU学習を開始', key='training_start', disabled=not real):
        try:
            ident = start_training(db_path=db_path, alpha=float(alpha))
            st.success(f'学習を受け付けました（ジョブID {ident}）。進行状況を更新して確認してください。')
        except (ValueError, TypeError, OSError, sqlite3.Error, RuntimeError) as exc:
            st.error(f'学習を開始できませんでした: {exc}')
    st.button('進行状況・モデル一覧を更新', key='training_refresh')
    jobs = list_jobs(db_path)
    if not jobs:
        st.info('まだ学習ジョブはありません。')
    else:
        st.dataframe(pd.DataFrame([{k: row.get(k) for k in
                     ('id', 'status', 'progress', 'sample_count', 'created_at', 'finished_at', 'message')}
                     for row in jobs]), hide_index=True, width='stretch')
        for job in jobs[:3]:
            st.write(f"ジョブ {job['id']}: {job['status']} — {job.get('message') or ''}")
            st.progress(max(0, min(100, int(job.get('progress') or 0))))
            if job.get('error'):
                st.error(f"ジョブ {job['id']}: {job['error']}")
    _render_models(db_path)


def _render_samples(samples, products, db_path):
    st.subheader('登録した学習データ')
    if not samples:
        st.info('学習データはまだありません。写真と実測重量を登録してください。')
        return
    shown = pd.DataFrame([{k: row.get(k) for k in
             ('id', 'actual_weight_g', 'mode', 'product_id', 'pasta_type', 'thickness_mm',
              'source', 'captured_at', 'registered_at', 'session_id', 'batch_id', 'version')}
             for row in samples])
    st.dataframe(shown, hide_index=True, width='stretch')
    mapping = {row['id']: row for row in samples}
    chosen = st.selectbox('編集・確認する学習データID', [None] + list(mapping),
                          format_func=lambda value: '選択してください' if value is None else str(value),
                          key='training_selected_sample')
    if chosen is None:
        return
    sample = mapping[chosen]
    try:
        st.image(sample['image_path'], caption=f"登録ID {chosen} / {sample['source']}", width='stretch')
    except (OSError, ValueError) as exc:
        st.error(f'登録写真を表示できませんでした: {exc}')
    with st.expander('このデータのラベルを編集', expanded=True):
        with st.form(f'training_edit_{chosen}_{sample["version"]}'):
            changes = _fields(f'training_edit_{chosen}_{sample["version"]}', products, sample)
            update = st.form_submit_button('ラベル変更を保存')
        if update:
            try:
                update_sample(chosen, changes, db_path=db_path, expected_version=sample['version'])
                st.success('ラベルを更新しました。過去の実験では、学習時のラベルを確認できます。')
            except (ValueError, TypeError, OSError, sqlite3.Error) as exc:
                st.error(f'更新できませんでした: {exc}')
    confirm = st.checkbox('この画像を今後の学習対象から削除する', key=f'training_delete_confirm_{chosen}')
    if st.button('選択した学習データを削除', key=f'training_delete_{chosen}', disabled=not confirm):
        try:
            delete_sample(chosen, db_path=db_path, expected_version=sample['version'])
            st.success('学習対象から削除しました。既存実験の再現に必要な画像は保持します。')
        except (ValueError, TypeError, OSError, sqlite3.Error) as exc:
            st.error(f'削除できませんでした: {exc}')


def _render_models(db_path):
    st.subheader('モデル管理・評価結果')
    models = list_models(db_path)
    try:
        active = get_active_model(db_path)
    except (OSError, ValueError, sqlite3.Error) as exc:
        st.error(f'選択中のモデルを読み込めません。別のモデルを選択してください: {exc}')
        active = None
    if active:
        st.caption(f"測定に使用するモデル: ID {active['id']}。モデルを有効にしても推定精度を保証しません。")
        if st.button('モデル採用を撤回してOpenCVへ戻す',key='training_deactivate'):
            deactivate_model(db_path)
            st.success('モデルの選択を解除しました。モデルと実験履歴は保持します。')
    else:
        st.info('学習モデルは未選択です。現在はOpenCVで測定します。')
    if not models:
        st.caption('モデルは学習成功時に保存され、次のアプリ起動時も読み込めます。')
        return
    mapping = {model['id']: model for model in models}
    st.dataframe(pd.DataFrame([{k: row.get(k) for k in
                 ('id', 'job_id', 'created_at', 'source', 'active')} for row in models]),
                 hide_index=True, width='stretch')
    chosen = st.selectbox('確認・切り替えるモデルID', [None] + list(mapping),
                          format_func=lambda value: '選択してください' if value is None else str(value),
                          key='training_selected_model')
    if chosen is None:
        return
    model = mapping[chosen]
    if model.get('revoked_reason'):
        st.warning('ラベルを訂正する前のモデルです。表示中の評価には旧ラベルを使っています。新しい台帳で学習し直してください。')
    if st.button('このモデルを測定画面で使用', key='training_activate', disabled=model.get('source') != 'real' or bool(model.get('revoked_reason'))):
        try:
            activate_model(chosen, db_path=db_path)
            st.success(f'モデルID {chosen}を選択しました。測定画面で学習モデル方式を選べます。')
        except (ValueError, TypeError, OSError, sqlite3.Error) as exc:
            st.error(f'モデルを読み込めませんでした: {exc}')
    if model.get('source') != 'real':
        st.warning('このモデルは合成画像テスト用です。実写真の測定用には切り替えられません。')
    if model.get('report'):
        _render_report(model['report'])


def _render_report(report):
    st.caption(report.get('notice', 'val評価。testは別途実施してください。'))
    st.write('データ分割:', report.get('split_counts', {}))
    if report.get('split_group_counts'):st.write('独立グループ数:',report['split_group_counts'])
    if report.get('comparison'):st.write('両方式で推定できた写真の比較',report['comparison'])
    rows = []
    details = []
    for method, label in (('regression', '画像回帰'), ('opencv', 'OpenCV本数検出')):
        result = report.get(method) or {}
        overall = result.get('overall') or {}
        rows.append({'方式': label, **overall})
        for item in result.get('rows', []):
            pred = item.get('predicted_g')
            details.append({'方式': label, '撮影状態': item.get('mode'),
                            '実測g': item.get('actual_weight_g'), '推定g': pred,
                            '絶対誤差g': abs(pred - item['actual_weight_g']) if pred is not None else None,
                            '成功': item.get('success'), '理由': item.get('reason')})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption('MAE/RMSE/MAPEは推定できた写真だけで計算します。各方式の失敗数と成功率も確認してください。')
    if details:
        frame = pd.DataFrame(details)
        st.dataframe(frame, hide_index=True, width='stretch')
        chart = frame[frame['成功'] == True].dropna(subset=['実測g', '推定g'])
        if len(chart):
            st.scatter_chart(chart, x='実測g', y='推定g', color='方式', width='stretch')
        else:
            st.info('推定成功がないため、比較グラフは表示しません。失敗理由と撮影条件を確認してください。')
    with st.expander('撮影状態・重量別の誤差'):
        for method, label in (('regression', '画像回帰'), ('opencv', 'OpenCV本数検出')):
            by = (report.get(method) or {}).get('by') or {}
            for field, title in (('mode', '撮影状態'), ('actual_weight_g', '実測重量')):
                entries = by.get(field) or {}
                if entries:
                    st.write(f'{label}: {title}別')
                    st.dataframe(pd.DataFrame([{title: key, **value} for key, value in entries.items()]),
                                 hide_index=True, width='stretch')
