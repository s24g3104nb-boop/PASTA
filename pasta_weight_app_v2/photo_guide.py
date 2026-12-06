"""Illustrated capture instructions for the everyday dry-pasta workflow."""
import streamlit as st


def render_overhead_guide():
    st.html("""
    <section class="pl-photo-guide" aria-labelledby="pl-guide-heading">
      <h2 id="pl-guide-heading">真上から撮影してください</h2>
      <div class="pl-guide-comparison">
        <figure class="pl-guide-example pl-guide-correct">
          <div class="pl-guide-scene" aria-hidden="true">
            <span class="pl-guide-phone"></span><span class="pl-guide-angle">↓ 90°</span>
            <span class="pl-guide-tray"></span>
          </div>
          <figcaption>✓ 真上（約90°）</figcaption>
        </figure>
        <figure class="pl-guide-example pl-guide-incorrect">
          <div class="pl-guide-scene" aria-hidden="true">
            <span class="pl-guide-phone"></span><span class="pl-guide-angle">↓</span>
            <span class="pl-guide-tray"></span>
          </div>
          <figcaption>✕ 斜めから</figcaption>
        </figure>
      </div>
      <p>スマートフォンを背景と平行に構え、背景に対して垂直に撮ります。</p>
      <ul class="pl-guide-tips">
        <li><span aria-hidden="true">◼</span> 暗い無地の背景を使う</li>
        <li><span aria-hidden="true">≋</span> 重ねずに平らに広げる</li>
        <li><span aria-hidden="true">⌗</span> 麺全体を画面に収める</li>
        <li><span aria-hidden="true">✦</span> 強い反射や影を避ける</li>
      </ul>
    </section>
    """)
