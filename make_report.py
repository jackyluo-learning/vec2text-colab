#!/usr/bin/env python
"""
make_report.py — build the self-contained HTML report for the clustering experiments.

Reads the PNGs produced by compare_embeddings.py / compare_mask.py / eval_clusters.py
and the metrics in eval_external_metrics.json, embeds everything as data: URIs, and
writes ONE standalone HTML file (no external assets, opens offline).

Usage:
  python make_report.py                 # -> vec2text_results/clustering_report.html
  python make_report.py --out foo.html
"""
import argparse
import base64
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent
CLU = REPO / "vec2text_results" / "clustering"


def b64(name):
    p = CLU / name
    if not p.exists():
        raise SystemExit(f"missing figure: {p}\nrun the corresponding script first.")
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def metrics_rows():
    """Build the AMI table rows from the saved eval_external_metrics.json."""
    fp = CLU / "eval_external_metrics.json"
    if not fp.exists():
        return "<tr><td colspan='6'>eval_external_metrics.json not found — run eval_clusters.py</td></tr>"
    d = json.load(open(fp))
    order = sorted(d, key=lambda k: -d[k]["ami"])
    out = []
    for i, k in enumerate(order):
        v = d[k]
        win = ' class="win"' if i == 0 else ""
        out.append(
            f"<tr{win}><td>{k}</td>"
            f"<td>{v['ami']:.3f}</td><td>{v['v']:.3f}</td><td>{v['ari']:.3f}</td>"
            f"<td>{v['purity']:.3f} <span class='chance'>(随机 {v['purity_chance']:.3f})</span></td>"
            f"<td class='dim'>{v['silhouette']:.3f}</td></tr>"
        )
    return "\n".join(out)


CSS = r"""
  :root{
    --bg:#F7F8FA; --surface:#FFFFFF; --surface-2:#F0F3F6;
    --ink:#14202B; --text:#38434F; --muted:#6B7783; --hair:#E3E8ED;
    --accent:#0E7C86; --accent-ink:#0A5A62; --accent-soft:#0E7C8615;
    --good:#1F8A5B; --warn:#B4741A; --crit:#C0453B;
    --shadow:0 1px 2px rgba(20,32,43,.04), 0 8px 24px rgba(20,32,43,.05);
    --font-sans:system-ui,-apple-system,"PingFang SC","Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    --font-mono:ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace;
  }
  @media (prefers-color-scheme:dark){
    :root{
      --bg:#0D1319; --surface:#141C24; --surface-2:#1B242D;
      --ink:#E8EEF4; --text:#AEBAC6; --muted:#7C8894; --hair:#26313B;
      --accent:#3AB4BE; --accent-ink:#7FD6DD; --accent-soft:#3AB4BE1F;
      --good:#46B888; --warn:#D69A4A; --crit:#E0776C;
      --shadow:0 1px 2px rgba(0,0,0,.25), 0 10px 30px rgba(0,0,0,.35);
    }
  }
  :root[data-theme="light"]{
    --bg:#F7F8FA; --surface:#FFFFFF; --surface-2:#F0F3F6;
    --ink:#14202B; --text:#38434F; --muted:#6B7783; --hair:#E3E8ED;
    --accent:#0E7C86; --accent-ink:#0A5A62; --accent-soft:#0E7C8615;
    --good:#1F8A5B; --warn:#B4741A; --crit:#C0453B;
    --shadow:0 1px 2px rgba(20,32,43,.04), 0 8px 24px rgba(20,32,43,.05);
  }
  :root[data-theme="dark"]{
    --bg:#0D1319; --surface:#141C24; --surface-2:#1B242D;
    --ink:#E8EEF4; --text:#AEBAC6; --muted:#7C8894; --hair:#26313B;
    --accent:#3AB4BE; --accent-ink:#7FD6DD; --accent-soft:#3AB4BE1F;
    --good:#46B888; --warn:#D69A4A; --crit:#E0776C;
    --shadow:0 1px 2px rgba(0,0,0,.25), 0 10px 30px rgba(0,0,0,.35);
  }

  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);font-family:var(--font-sans);
       line-height:1.7;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
  .wrap{max-width:1040px;margin:0 auto;padding:clamp(1.5rem,4vw,3.5rem) clamp(1rem,4vw,2rem)}

  .eyebrow{font-family:var(--font-mono);font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;
           color:var(--accent-ink);font-weight:600}
  h1{font-size:clamp(1.85rem,4.4vw,2.6rem);line-height:1.15;color:var(--ink);margin:.5rem 0 .4rem;
     font-weight:700;letter-spacing:-.015em;text-wrap:balance}
  h2{font-size:clamp(1.2rem,2.6vw,1.42rem);color:var(--ink);font-weight:650;letter-spacing:-.01em;
     margin:0;text-wrap:balance}
  .lede{font-size:1.06rem;color:var(--text);max-width:64ch}
  p{margin:.7rem 0}
  a{color:var(--accent-ink);text-decoration:none;border-bottom:1px solid var(--accent-soft)}

  header.hero{border-bottom:1px solid var(--hair);padding-bottom:1.6rem;margin-bottom:.5rem}
  .chips{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.1rem}
  .chip{font-family:var(--font-mono);font-size:.75rem;color:var(--muted);background:var(--surface-2);
        border:1px solid var(--hair);border-radius:999px;padding:.28rem .7rem;white-space:nowrap}
  .chip b{color:var(--ink);font-weight:600}

  section{padding:2.2rem 0;border-bottom:1px solid var(--hair)}
  .sec-head{display:flex;align-items:baseline;gap:.8rem;margin-bottom:1rem}
  .sec-no{font-family:var(--font-mono);font-size:.8rem;color:var(--accent);font-weight:600;
          border:1px solid var(--accent-soft);border-radius:6px;padding:.15rem .5rem;flex:none}

  figure{margin:1.4rem 0 .6rem}
  .fig-frame{background:var(--surface);border:1px solid var(--hair);border-radius:12px;
             padding:.6rem;box-shadow:var(--shadow);overflow-x:auto}
  .fig-frame img{display:block;width:100%;min-width:640px;max-width:100%;height:auto;border-radius:6px}
  figcaption{font-family:var(--font-mono);font-size:.76rem;color:var(--muted);margin-top:.6rem;
             padding-left:.1rem}

  .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.7rem;margin:1.2rem 0}
  .stat{background:var(--surface);border:1px solid var(--hair);border-radius:10px;padding:.8rem .9rem}
  .stat .k{font-family:var(--font-mono);font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;
           color:var(--muted)}
  .stat .v{font-family:var(--font-mono);font-variant-numeric:tabular-nums;font-size:1.5rem;
           font-weight:600;color:var(--ink);margin-top:.25rem;line-height:1}
  .stat .sub{font-family:var(--font-mono);font-size:.72rem;color:var(--muted);margin-top:.2rem}
  .stat.win{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent-soft)}
  .stat.win .v{color:var(--accent-ink)}
  .stat.flag{border-color:color-mix(in srgb,var(--warn) 45%,var(--hair))}
  .stat.flag .v{color:var(--warn)}

  .tbl-wrap{overflow-x:auto;margin:1.2rem 0;border:1px solid var(--hair);border-radius:10px;
            background:var(--surface);box-shadow:var(--shadow)}
  table{border-collapse:collapse;width:100%;min-width:620px;font-size:.9rem}
  th,td{text-align:left;padding:.62rem .85rem;border-bottom:1px solid var(--hair)}
  th{font-family:var(--font-mono);font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;
     color:var(--muted);font-weight:600;background:var(--surface-2)}
  td{font-variant-numeric:tabular-nums}
  td:not(:first-child){font-family:var(--font-mono)}
  tr:last-child td{border-bottom:none}
  tr.win td{background:var(--accent-soft)}
  tr.win td:first-child{font-weight:600;color:var(--accent-ink)}
  .chance{color:var(--muted);font-size:.8em}
  .dim{color:var(--muted)}

  ul.notes{list-style:none;padding:0;margin:1rem 0;display:flex;flex-direction:column;gap:.55rem}
  ul.notes li{padding-left:1.3rem;position:relative;color:var(--text)}
  ul.notes li::before{content:"";position:absolute;left:.15rem;top:.62em;width:.42rem;height:.42rem;
                      border-radius:50%;background:var(--accent)}
  ul.notes li b{color:var(--ink);font-weight:600}
  code{font-family:var(--font-mono);font-size:.85em;background:var(--surface-2);border:1px solid var(--hair);
       border-radius:5px;padding:.08em .38em;color:var(--ink)}

  .callout{border-left:3px solid var(--accent);background:var(--accent-soft);border-radius:0 10px 10px 0;
           padding:.9rem 1.1rem;margin:1.2rem 0}
  .callout.warn{border-left-color:var(--warn);background:color-mix(in srgb,var(--warn) 9%,transparent)}
  .callout .lab{font-family:var(--font-mono);font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;
                font-weight:600;color:var(--accent-ink)}
  .callout.warn .lab{color:var(--warn)}
  .callout p{margin:.35rem 0 0;color:var(--text)}

  pre{background:var(--ink);color:#E9EEF3;border-radius:10px;padding:1rem 1.1rem;overflow-x:auto;
      font-family:var(--font-mono);font-size:.82rem;line-height:1.65;box-shadow:var(--shadow)}
  pre .cm{color:#8FA3B0}

  footer{padding:1.8rem 0 .5rem;color:var(--muted);font-family:var(--font-mono);font-size:.76rem}
  .legend{display:flex;flex-wrap:wrap;gap:1rem;margin:.8rem 0 0;font-family:var(--font-mono);font-size:.78rem}
  .legend span{display:inline-flex;align-items:center;gap:.4rem;color:var(--text)}
  .dot{width:.62rem;height:.62rem;border-radius:50%;flex:none}

  .model-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(258px,1fr));gap:.8rem;margin-top:1.3rem}
  .mcard{background:var(--surface);border:1px solid var(--hair);border-radius:10px;padding:1rem 1.05rem;box-shadow:var(--shadow)}
  .mcard .mh{display:flex;align-items:center;gap:.5rem;margin-bottom:.7rem}
  .mcard .mdot{width:.7rem;height:.7rem;border-radius:50%;flex:none}
  .mcard .mname{font-family:var(--font-mono);font-size:.85rem;font-weight:600;color:var(--ink)}
  .mcard .mmeta{font-family:var(--font-mono);font-size:.68rem;color:var(--muted);margin-left:auto;white-space:nowrap}
  .mcard dl{margin:0;display:flex;flex-direction:column;gap:.45rem}
  .mcard dt{font-family:var(--font-mono);font-size:.66rem;letter-spacing:.06em;text-transform:uppercase;color:var(--accent-ink);font-weight:600}
  .mcard dd{margin:.05rem 0 0;font-size:.88rem;color:var(--text);line-height:1.55}
  .mcard .why{margin-top:.55rem;padding-top:.6rem;border-top:1px dashed var(--hair);font-size:.85rem;color:var(--text)}
  .mcard .why b{color:var(--ink);font-weight:600}
"""

BODY = r"""
<div class="wrap">

  <header class="hero">
    <div class="eyebrow">vec2text · 语义 k-匿名防御 · 自底向上意图分类</div>
    <h1>买房问句聚类：embedding、掩码与外部指标</h1>
    <p class="lede">给 LMI 反演攻击做“语义 k-匿名”防御的第一步——把用户 prompt 按意图聚成簇，每簇改写成一条通用 prompt。
    这里用 k-means 在两个真实买房问句数据集上验证聚类，对比三种句向量模型的分离度、掩码敏感值的影响，
    以及最关键的一步：<b>用人工标签做外部验证（AMI）</b>。</p>
    <div class="chips">
      <span class="chip">数据集 · <b>realestate-instructions</b> n=1100</span>
      <span class="chip">数据集 · <b>StackExchange money</b> n=400 / 782</span>
      <span class="chip">模型 · <b>MiniLM · e5 · bge</b></span>
      <span class="chip">聚类 · <b>cosine k-means</b></span>
    </div>
  </header>

  <section>
    <div class="sec-head"><span class="sec-no">00</span><h2>方法与实验配置</h2></div>
    <p>每条问句用 <b>dense sentence-transformer</b> 编码，<b>L2 归一</b>后跑 k-means——归一让欧氏 k-means 等价于余弦/球面
    k-means。<b>不用 TF-IDF</b>（在真实多样问句上会因稀疏而只抓表面词）。</p>

    <div class="callout warn">
      <div class="lab">读数前必读 · 四个实验的配置不同</div>
      <p>本页有四组实验，<b>n、k、数据集各不相同，数字不可跨表混用</b>。引用时务必连配置一起标注。</p>
    </div>

    <div class="tbl-wrap">
      <table>
        <thead><tr><th>实验</th><th>数据集</th><th>n</th><th>k</th><th>需要标签</th><th>产出指标</th></tr></thead>
        <tbody>
          <tr><td>① 模型分离度</td><td>realestate-instructions</td><td>1100</td><td>12</td><td>否</td><td>silhouette / DB</td></tr>
          <tr><td>② 模型分离度</td><td>StackExchange <code>mortgage</code></td><td>400</td><td>10</td><td>否</td><td>silhouette / DB</td></tr>
          <tr><td>③ 掩码影响</td><td>StackExchange <code>mortgage</code></td><td>400</td><td>10</td><td>否</td><td>ARI(raw, masked)</td></tr>
          <tr class="win"><td>④ 外部验证</td><td>StackExchange <b>8 个 tag</b></td><td>782</td><td>8</td><td><b>是</b></td><td><b>AMI / V / ARI / purity</b></td></tr>
        </tbody>
      </table>
    </div>

    <p><b>关键约束：AMI 只能在实验 ④ 上算</b>，因为它需要人工 ground truth，而 realestate-instructions
    <b>没有任何标签</b>。把 ④ 的 AMI 和 ① 的 silhouette 写进同一张“n=1100, k=12”的表，是常见但严重的错误。</p>

    <div class="legend">
      <span><span class="dot" style="background:#2E7BD6"></span>all-MiniLM-L6-v2 · 缓存 baseline · 384d</span>
      <span><span class="dot" style="background:#E08A2B"></span>intfloat/e5-base-v2 · 加 <code>query:</code> 前缀 · 768d</span>
      <span><span class="dot" style="background:#3B9E52"></span>BAAI/bge-base-en-v1.5 · 768d</span>
    </div>

    <p style="margin-top:1.4rem">三者都是 <b>bi-encoder（双编码器）</b>：把每条句子独立编码成一个定长向量，再比余弦——所以能快速 embed 几千条 prompt。
    它们的差别只在<b>池化方式、是否要前缀、训练语料/目标</b>，这正好解释了后面的排名。</p>

    <div class="model-cards">
      <div class="mcard">
        <div class="mh"><span class="mdot" style="background:#2E7BD6"></span><span class="mname">all-MiniLM-L6-v2</span><span class="mmeta">384d · ~22M</span></div>
        <dl>
          <dt>机制</dt><dd>6 层<b>蒸馏</b> Transformer。用<b>深度自注意力蒸馏</b>让小模型模仿大教师的注意力分布，再在约 10 亿句对上用<b>对比学习</b>微调成句编码器，<b>mean-pooling</b> 取句向量。</dd>
          <dt>前缀</dt><dd>无需前缀，天生做对称相似。</dd>
        </dl>
        <div class="why"><b>结果：</b>silhouette 上两个数据集都最高；但按 AMI 排第二。</div>
      </div>
      <div class="mcard">
        <div class="mh"><span class="mdot" style="background:#E08A2B"></span><span class="mname">intfloat/e5-base-v2</span><span class="mmeta">768d · ~110M</span></div>
        <dl>
          <dt>机制</dt><dd>BERT-base 骨干，mean-pooling。先在海量弱监督句对（<b>CCPairs</b>）对比预训练，再在 NLI / MS-MARCO 微调。核心是为<b>检索</b>而训——query 和 passage 是不同角色。</dd>
          <dt>前缀</dt><dd><b>必须加</b> <code>query:</code>；对称任务全用 <code>query:</code>。</dd>
        </dl>
        <div class="why"><b>结果：</b>两个指标下都垫底——甜点是非对称检索，不是对称问句聚类。</div>
      </div>
      <div class="mcard">
        <div class="mh"><span class="mdot" style="background:#3B9E52"></span><span class="mname">BAAI/bge-base-en-v1.5</span><span class="mmeta">768d · ~110M</span></div>
        <dl>
          <dt>机制</dt><dd>BERT-base，<b>CLS pooling</b>（取 [CLS]，不是 mean）。RetroMAE 式预训练 + 带<b>难负例</b>的对比微调 + 指令微调；v1.5 校准了余弦分布。</dd>
          <dt>前缀</dt><dd>对称聚类 v1.5 可省（代码对 bge 不加前缀）。</dd>
        </dl>
        <div class="why"><b>结果：</b>silhouette 第二，但 <b>AMI 第一</b>——真正贴合人工分类的是它。</div>
      </div>
    </div>
  </section>

  <section>
    <div class="sec-head"><span class="sec-no">01</span><h2>实验① realestate-instructions — 真实数据按主题聚，不是按模板</h2></div>
    <p><b>n=1100，k=12，无标签，只能算 silhouette。</b>三模型分离度几乎一样，且抓到的主题高度一致——说明聚类是真结构。</p>
    <div class="stats">
      <div class="stat win"><div class="k">MiniLM silhouette@12</div><div class="v">0.101</div><div class="sub">min_size 63</div></div>
      <div class="stat"><div class="k">bge silhouette@12</div><div class="v">0.099</div><div class="sub">min_size 53</div></div>
      <div class="stat"><div class="k">e5 silhouette@12</div><div class="v">0.084</div><div class="sub">min_size 58</div></div>
    </div>
    <figure>
      <div class="fig-frame"><img alt="realestate 三模型 silhouette 曲线与 2D UMAP 簇图对比" src="__IMG_RE__"></div>
      <figcaption>上：silhouette / Davies-Bouldin 随 k 变化。下：各模型 k=12 的 2D UMAP 簇图，簇心标注 top 词。</figcaption>
    </figure>
    <ul class="notes">
      <li><b>主题一致且可读</b>：税务/1031、融资/hard-money、syndication、装修预算、承包商、物业管理、租客/租约、找 off-market、砍价、结清成本。</li>
      <li><b>唯一干净分离的孤岛是 <code>syndication</code></b>；中心永远是一坨重叠（property/flip/contractor/deal 缠在一起）。</li>
    </ul>
  </section>

  <section>
    <div class="sec-head"><span class="sec-no">02</span><h2>实验② StackExchange money — 更紧的语义连续体</h2></div>
    <p><b>n=400，k=10，单一 <code>mortgage</code> 标签。</b>因为全是房贷话题，子主题挨得更近，分离度比 realestate 更低。</p>
    <div class="stats">
      <div class="stat win"><div class="k">MiniLM silhouette@10</div><div class="v">0.051</div><div class="sub">min_size 20</div></div>
      <div class="stat"><div class="k">bge silhouette@10</div><div class="v">0.044</div><div class="sub">min_size 13</div></div>
      <div class="stat"><div class="k">e5 silhouette@10</div><div class="v">0.025</div><div class="sub">min_size 15</div></div>
    </div>
    <figure>
      <div class="fig-frame"><img alt="StackExchange money 三模型 silhouette 曲线与 2D UMAP 簇图对比" src="__IMG_SE__"></div>
      <figcaption>同上布局。许多簇的 top 词都是 “mortgage”/“house”——语料太同质，词级标签区分度下降。</figcaption>
    </figure>
    <ul class="notes">
      <li><b>silhouette 只有 0.02–0.05</b>：所有问句都在讲房贷，是个紧密连续体，k-means 是硬切出来的。</li>
      <li><b>但它带真实 $ 金额</b>（273 个），所以适合下一步看掩码 + 后续量 l-diversity。</li>
    </ul>
  </section>

  <section>
    <div class="sec-head"><span class="sec-no">03</span><h2>实验③ 掩码 vs 不掩码 — 敏感值确实在影响聚类</h2></div>
    <p><b>n=400，k=10，bge。</b>k-匿名设计要求先把已知敏感 span（<code>&lt;AMOUNT&gt;/&lt;PCT&gt;/&lt;NUM&gt;</code>）换成占位符再 embedding，
    让聚类只看意图、不看 secret。实测掩码抹掉全部 273 个金额后，聚类被<b>显著重排</b>。</p>
    <div class="stats">
      <div class="stat"><div class="k">$ 金额 before → after</div><div class="v">273→0</div><div class="sub">掩码生效</div></div>
      <div class="stat flag"><div class="k">ARI(raw, masked)</div><div class="v">0.373</div><div class="sub">partition 明显改变</div></div>
      <div class="stat flag"><div class="k">masked min_size</div><div class="v">1</div><div class="sub">出现 singleton</div></div>
    </div>
    <figure>
      <div class="fig-frame"><img alt="SE 掩码前后 2D UMAP 簇图并排对比" src="__IMG_MASK__"></div>
      <figcaption>左 RAW / 右 MASKED，同一份 400 条、bge、k=10。ARI=0.373 表示两个划分只共享部分结构。</figcaption>
    </figure>
    <div class="callout">
      <div class="lab">为什么这条对防御重要</div>
      <p>ARI 只有 0.37，说明<b>不掩码时 $ 金额本身在牵引聚类</b>——“能不能负担 $X 的房”会按金额档位分开。这正是 l-diversity 风险：
      簇一旦按 secret 分，改写后仍会泄露金额档。<b>所以“embedding 前先掩码”不是可选项，是必须。</b></p>
    </div>
    <div class="callout warn">
      <div class="lab">措辞更正</div>
      <p>掩码<b>从来不负责</b>提供 k-匿名保证。真正的事实是：<b>普通 k-means 不保证最小簇大小</b>（实测 18/40 组低于 k=10，掩码后还出现
      <code>min_size=1</code> 的 singleton = 零匿名），而 <b>MDAV 微聚合由构造保证</b>（40/40 组 =10）。</p>
    </div>
  </section>

  <section>
    <div class="sec-head"><span class="sec-no">04</span><h2>实验④ 外部验证 AMI — 换掉 silhouette 这把错尺子</h2></div>
    <p><b>n=782，k=8，8 个 StackExchange 人工 tag</b>（mortgage / first-time-home-buyer / down-payment / refinance /
    real-estate / home-insurance / property-taxes / credit-score）。silhouette 是<b>内部几何</b>指标，只奖励“紧凑的圆团”，
    和“是不是有意义的意图类”无关。这里改用<b>外部一致性</b>：聚类划分与人工标签的吻合程度。</p>

    <div class="tbl-wrap">
      <table>
        <thead><tr><th>模型</th><th>AMI ↑</th><th>V-measure ↑</th><th>ARI ↑</th><th>purity ↑</th><th>silhouette</th></tr></thead>
        <tbody>
__METRICS_ROWS__
        </tbody>
      </table>
    </div>

    <p>AMI / ARI <b>已做随机校正</b>（0 = 与随机划分无异，1 = 完全一致）；purity 未校正，故并列给出置换基线。
    <b>purity 0.72 对随机 0.18</b>——约七成问题落进了“多数派恰好是其真实 tag”的簇。这是<b>“好”的区间</b>，
    和 silhouette 0.03–0.11 给人的“一团糟”印象完全相反。</p>

    <figure>
      <div class="fig-frame"><img alt="AMI 与 silhouette 随 k 变化的对比曲线" src="__IMG_EVAL__"></div>
      <figcaption>左：AMI vs 人工标签（外部，现用）。右：silhouette（内部几何，已弃用为主指标）。</figcaption>
    </figure>

    <div class="callout">
      <div class="lab">两个指标互相矛盾 —— 而且 silhouette 连 k 都选错</div>
      <p><b>排名不一致</b>：silhouette 说 MiniLM 最好，AMI 说 <b>bge 最好</b>（0.573 vs 0.542）。稳的部分是 e5 两个指标都垫底。<br>
      <b>更严重的是选 k</b>：silhouette 随 k <b>单调下降</b>，照它选会选到测试范围的最小值 k=4（只是“簇越少越紧”，无意义）；
      而 <b>AMI 有真正的峰，落在 k≈6–8</b>，正好贴近真实的 8 个标签——说明聚类在正确粒度上抓到了结构。</p>
    </div>

    <ul class="notes">
      <li><b>为什么 AMI 能跨 k 比较</b>：原始互信息随划分变细单调上升（每点一簇时“完美”预测标签）。AMI 减去了“随机划分在同 k 下的期望互信息”，消除该偏差——实测每点一簇时 NMI 仍报 0.474，而 <b>AMI 精确归零</b>。</li>
      <li><b>峰值略偏小（6 &lt; 8）本身有信息量</b>：<code>mortgage</code> / <code>refinance</code> / <code>down-payment</code> 语义重叠，数据的自然粒度比 tag 集稍粗。</li>
      <li><b>AMI 高 ≠ 防御可用</b>：AMI 是整体统计一致性，而 k-匿名要求<b>组内无一例外</b>——一个 outlier 就让整组的 canonical 改写失效。这正是后续效用地板失败的原因。</li>
    </ul>
  </section>

  <section>
    <div class="sec-head"><span class="sec-no">05</span><h2>结论</h2></div>
    <ul class="notes">
      <li><b>指标层级</b>：<s>silhouette（内部几何）</s> → <b>外部一致性 AMI / purity−chance = 当前验收标准</b> → LLM 效用地板（≥4/5）= 最终裁决。</li>
      <li><b>embedding 选型取决于用哪把尺子</b>：按 silhouette 选 MiniLM，按 AMI 选 <b>bge</b>。既然 AMI 才是有意义的那把，<b>bge 是推荐项</b>；MiniLM 胜在已缓存、最快，适合快速迭代。e5 在两个指标下都最弱。</li>
      <li><b>别拿 silhouette 选 k</b>：它在语义连续体上单调下降，会系统性选到最小 k。按目标意图粒度定 k，用 AMI 曲线佐证。</li>
      <li><b>embedding 前必须掩码敏感 span</b>：ARI 0.37 证明 secret 在影响分组。</li>
      <li><b>k-means 只做“意图发现”，不做“k-匿名发布”</b>：它不保证每簇 ≥k。发布层用 size-constrained k-means / MDAV，并单独对敏感 span 强制 l-diversity / t-closeness。</li>
    </ul>
  </section>

  <section style="border-bottom:none">
    <div class="sec-head"><span class="sec-no">06</span><h2>复现</h2></div>
    <pre><span class="cm"># ① / ② 三模型分离度对比</span>
python compare_embeddings.py --dataset realestate --k 12 --k-range 4 20
python compare_embeddings.py --dataset stackexchange --se-tag mortgage --n 400 --k 10

<span class="cm"># ③ 掩码 vs 不掩码</span>
python compare_mask.py --dataset stackexchange --se-tag mortgage --n 400 --k 10 \
       --model BAAI/bge-base-en-v1.5

<span class="cm"># ④ 外部验证（AMI，需人工 tag）</span>
python eval_clusters.py --n-per-tag 100

<span class="cm"># 发布层：MDAV + k / l-diversity / t-closeness</span>
python release_layer.py --dataset stackexchange --se-tag mortgage --n 400 --k-anon 10

<span class="cm"># 重新生成本页</span>
python make_report.py</pre>
  </section>

  <footer>cluster_prompts.py · compare_embeddings.py · compare_mask.py · eval_clusters.py · release_layer.py · judge_utility.py
  · 图与指标存于 vec2text_results/clustering/</footer>

</div>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "vec2text_results" / "clustering_report.html"))
    args = ap.parse_args()

    html = ("<title>买房问句聚类 · embedding、掩码与外部指标</title>\n<style>" + CSS + "</style>\n" + BODY)
    html = (html
            .replace("__IMG_RE__", b64("compare_realestate_k12.png"))
            .replace("__IMG_SE__", b64("compare_stackexchange_k10.png"))
            .replace("__IMG_MASK__", b64("mask_stackexchange_k10_bge-base-en-v1.5.png"))
            .replace("__IMG_EVAL__", b64("eval_external_vs_silhouette.png"))
            .replace("__METRICS_ROWS__", metrics_rows()))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}  ({len(html)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
