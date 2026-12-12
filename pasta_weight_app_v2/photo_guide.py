"""乾麺の置き方とカメラの角度を図で示す。"""
import streamlit as st


def render_overhead_guide():
    st.html("""
    <section class="pl-photo-guide" aria-labelledby="pl-guide-heading">
      <h2 id="pl-guide-heading">パスタは真上から撮る</h2>
      <div class="pl-guide-comparison">
        <figure class="pl-guide-example pl-guide-correct">
          <div class="pl-guide-scene" aria-hidden="true">
            <span class="pl-guide-phone"></span><span class="pl-guide-angle">↓ 90°</span>
            <span class="pl-guide-tray"></span>
          </div>
          <figcaption>○ 真上から</figcaption>
        </figure>
        <figure class="pl-guide-example pl-guide-incorrect">
          <div class="pl-guide-scene" aria-hidden="true">
            <span class="pl-guide-phone"></span><span class="pl-guide-angle">↓</span>
            <span class="pl-guide-tray"></span>
          </div>
          <figcaption>× 斜めから</figcaption>
        </figure>
      </div>
      <p>斜めからだと奥の麺が小さく写ります。スマホは台と平行に構えます。</p>
      <p>暗い無地の台に乾麺を重ねずに広げ、両端まで写してください。反射や影は避けます。</p>
    </section>
    """)
