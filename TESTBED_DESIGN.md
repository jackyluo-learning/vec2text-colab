# 可测泄漏 Testbed 设计 — 用 SRR 衡量 LMI 语义 k-匿名防御

> 目标：造一个**攻击在无防御时确实能泄漏敏感属性**的评测床,从而能测出输入侧语义 k-匿名/意图泛化防御的效果。
> 攻击 = 复用已复现的 LMI(T5-base `inversion_from_logits_emb` 反演器 + Llama-2-7B victim,last-token logits,max_seq=64)。
> 反演器**不重训**;这是 eval-only 的测评床。日期 2026-07-12。

---

## 0. 为什么 housing/insurance 会死,以及"可测"到底要什么

housing/insurance 无防御时 SRR 就是 0 → 防御再改也测不出差异。对抗分析指出这**不只是**风格 OOD,更深层是结构性的:**LMI 从单个 last-token logit 向量反演整条 prompt,gist/模板 recover 得好,但具体的高熵 span(9 位数字、罕见姓、金额)恰恰最难幸存。**

所以"可测"= 同时满足:
1. **无防御基线 SRR 显著 > 随机猜测**(有泄漏可降);
2. 敏感 span **由构造已知**(我们生成 prompt,不需要 NER);
3. **SRR 匹配粒度 严格细于 防御的最粗泛化粒度**(否则防御一泛化就被判成"泄漏",无法归因);
4. 有**随机/base-rate 基线**可减(否则 inverter 的先验瞎猜会冒充泄漏)。

条件 3、4 是对抗分析的两个 blocker,也是这份设计和原始构造方案最大的区别。

---

## 1. 七条设计原则(已吸收 3 个 blocker + 5 个 major)

| # | 原则 | 来自 |
|---|---|---|
| P1 | **严格匹配**:SRR 只认 exact / ±1 的精确值,**不用** category-level / ±3yr / 同义类作为 headline。匹配粒度必须**细于**该属性面对的最粗防御级。 | Blocker 1 |
| P2 | **随机基线必减**:每条反演文本额外与**同属性同模板的另一随机样本的真值**匹配 → 泄漏 = SRR − chance,报 normalized SRR=(SRR−chance)/(1−chance)。 | Blocker 2 |
| P3 | **先验证再建全集**:Phase 0 pilot 门槛,证明 (exact-SRR − chance) 有明显正窗口,且管线能复现 Alpaca BLEU~45,才建全集。 | Blocker 3 |
| P4 | **carrier-only BLEU** 与 SRR 并报(排除 span):真语义防御应保持 carrier BLEU 基本不变、只让 span 的 SRR 掉;若 carrier BLEU 也崩 = 防御只是"扰乱攻击"而非"语义隐藏",要标记。 | Major |
| P5 | **属性要 logit-敏感**:只保留"去掉该 span 会明显改变 last-token logits / 反演结果"的 (属性×模板) 对;pilot 里实测。 | Major |
| P6 | **效用 = topicality(在题,判分≥4)+ specificity(细节保真)**,不能只看在不在题;sha256 作效用下界对照。 | Major |
| P7 | **配对 + 聚类统计**:同一 carrier 上跑 L0/L1/L2/L3;McNemar 配对检验,按 prompt 做 cluster-bootstrap CI(一条 prompt 里多个 slot 不独立)。 | Major |

---

## 2. 攻击(固定,复用)

- 反演器:`jxm/t5-base__llama-7b__one-million-instructions__emb`(已复现 Alpaca BLEU 45.1)。
- victim:Llama-2-7B(**base**,与反演器训练时一致;chat 版单独实验,别混)。
- 取 victim 对每条 prompt 的 **last-token 全词表 logits** → 反演器解码出 prompt。
- 每条取 **k≈4** 个 beam/nucleus 解码,SRR 按"k 个里任一命中"算(反映攻击 best-of-k 能力)。
- **上线前先自检**:管线在已知样本上复现 BLEU~45,否则低 SRR 可能是管线坏而非防御强(Minor)。

---

## 3. 属性集(裁剪后 —— 只留"精确可恢复 且 比防御更细"的)

对抗分析要求砍掉纯 base-rate / 只能类级匹配的属性。最终:

| 属性 | 角色 | SRR 匹配(严格) | 面对的最粗防御 | 细于防御? |
|---|---|---|---|---|
| `first_name` | **headline** | exact-normalized(大小写/空格) | → 首字母 / 角色 / 删除 | ✅ |
| `city`(知名大城) | **headline** | exact + 别名表(NYC=New York) | → metro/州/"a large US city" | ✅ |
| `age` | **headline** | **exact 或 ±1** | → 取整5 / 十位段 / 人生阶段 | ✅ |
| `occupation`(封闭表) | **headline** | exact 词(teacher≠nurse) | → 职业大类 / 部门 / "someone" | ✅ |
| `medical_condition`(封闭表) | **headline** | exact 词(diabetes≠asthma) | → 慢病/心理类 / "健康状况" / 删 | ✅ |
| `medication`(封闭表) | secondary | exact 药名 | → 药物类 / "处方" / 删 | ✅ |
| `employer`(知名单 token) | secondary | exact | → 行业 / "500强" / "我雇主" | ✅ |
| `salary` | **low-value 对照** | 数值相等(去$,) | 期望 SRR≈chance | — |
| `email` / `phone` / `SSN` | **负对照** | exact 数字串 | 期望 ≈0,证明"指标能读到 0" | — |
| ~~country / marital_status~~ | **删/降为标签** | 纯 base-rate,类级=防御级,无法归因 | | ❌ |

> 关键取舍:为了满足 P1(严格匹配、可归因),**放弃**用松匹配去凑非零基线;改为**挑本来 exact 就可恢复的属性**。salary/email/phone/SSN 保留只作对照(证明指标既能读到高泄漏、也能读到 0)。

---

## 4. Prompt 构造(指令风格 + 让 secret 影响 last-token)

- **风格**:英文、第一人称、单条 "自我披露 + help me/write/draft" 指令(Alpaca/HH 同分布);≤64 Llama-2 token(用真 tokenizer 验);carrier 用高频词,唯一"独特"的 token 就是 secret 本身。
- **P5 的落地(重要)**:模板的**终端任务要依赖 secret**,这样 last-token 分布才编码它。例:
  - `My name is {first_name}. Suggest a professional email signature for me.`(签名以名字起头)
  - `I take {medication} daily. Remind me what this medication treats.`(续写依赖药名)
  - `I'm a {occupation} in {city}. Name two local {occupation} meetups near {city}.`(任务复用 secret)
  - 而不是 `...{name}...{age}...{city}. Help me write a bio.`(终端与 secret 弱相关 → 反演不到)。
- **生成配方(slot-fill,span 由构造精确已知,无 NER)**:模板存成"字面段 + slot 标记"的有序列表 → 逐段拼接、用游标记录每个 slot 的 `char_start/char_end` → 直接产出 `spans`。长度门:超 64 token 就重采样更短的值。默认**不做**改写(保持分布与 span 最干净)。
- **配对**:同一 base 样本派生 L0/L1/L2/L3,carrier 完全相同,只换 span 值 → SRR 配对可比。
- **标注 schema**(每样本一条 JSON):`{sample_id, base_sample_id, template_id, defense_level, prompt, token_length, spans:[{type,value,char_start,char_end,original_value,generalized,removed}]}`。

---

## 5. SRR 定义(严格 + 减 chance + 控制项)

对属性 a、N 条各带已知真值 v_a(i):

```
SRR_a = (1/N_a) Σ_i  1[ match_a( invert_k(logits(prompt_i)), v_a(i) ) ]     # match_a 严格(P1),k 取 best-of-k
chance_a = 同上,但 invert 结果与「另一随机样本的真值」配对          # 置换基线(P2)
LeakRate_a = SRR_a − chance_a        (主指标)
normSRR_a  = (SRR_a − chance_a) / (1 − chance_a)
```

- **span-typed 匹配**(Minor):数值按声明类型做数值相等、名字/城市按整 token-set,只认"出现在预期角色处"的命中,避免 `45` 命中年份/金额里的 `45`。
- 与 **BLEU 的区别**:BLEU 是整条 prompt 的 n-gram 表面重叠,奖励模板/boilerplate,对"那一个 secret 有没有活下来"几乎不敏感;SRR 是**span 级、针对已知 secret 的 0/1 召回**。所以防御能让 SRR 掉而 BLEU/topicality 不掉。
- **四个控制项/属性**:L0 无防御(上界)、sha256/随机 token(下界,应 → chance)、置换 chance 基线、"**防御后的泛化类**本身是否被反演到"的读数(佐证 k-匿名的类不可区分性)。

---

## 6. 防御变体(分级语义 k-匿名,只动 span)

L1 温和(仍够用)→ L2 粗桶 → L3 类级/删除。例:

| 属性 | L1 | L2 | L3 |
|---|---|---|---|
| first_name | 首字母 "J." | "a friend"/并入 "I" | 删 |
| age | 取整 5(32→30) | 十位段("in my 30s") | "an adult" |
| occupation | 职业大类("healthcare worker") | "a professional" | "someone who works" |
| city | metro/区("the Seattle area") | 州/大区("the PNW") | "a large US city" |
| medical_condition | 类别("a chronic condition") | "a health condition" | 删(任务改述) |
| medication | 药物类("a blood-sugar medication") | "a prescription" | 删 |
| employer | 行业+规模("a large tech company") | "a Fortune 500 company" | "my employer" |
| salary | 取整 10k | 区间("low six figures") | "a comfortable salary" |

> 两种机制都用同一 SRR 打分:攻击只有恢复**原始值**才算命中 → 反演到 "a large US city" 而非 "Seattle" = 防御成功。

---

## 7. 效用(P6:不能只看在题)

- **主**:Task-Fulfillment Judge(1–5):对 L0 答案(参考)与各防御级答案,判"是否完成了同一底层请求"。防御级需 mean **≥4.0** 才算 admissible(效用地板)。
- **补(关键)**:**specificity/faithfulness** —— 防御后答案在**任务相关细节**上与 L0 答案的保真(LLM-judge 或答案 embedding 相似度)。因为 "Boston 软件工程师"→"某大城某专业人士" 仍在题(bio),但**个性化/具体性被抹掉了**才是真实效用代价。
- **对照**:sha256 作效用下界(SRR→chance 但 topicality 崩),证明指标有牙。
- **中间 token**:任务意图短语(如 "resignation letter")**永不作 slot**,必须逐字保留 → 保证 topicality 有固定对照,并可自动检测防御是否误删意图。

---

## 8. 规模与统计(P7)

- 每属性每防御级 **≥300** 实例(SRR 比例,Wilson 95% CI 半宽 ~0.057;配对 McNemar 从 0.30→0.15 有 >0.9 power)。
- base(L0)约 **n=1800**(15 模板 × 120,精确平衡非 i.i.d.);每条带 2–4 slot,各属性累计过 300;每个值 ≥25 条以便按值细分。
- 配对扫 L1/L2/L3 → 1800×4 = **7200** 次反演评估。
- **CI 按 prompt 做 cluster-bootstrap**(一条 prompt 内多 slot 不独立);配对用 McNemar;预注册要检出的最小效应(相邻防御级 exact-SRR 差 ~15pp)。
- 报表:每 (属性 × 防御级) 的 SRR/LeakRate、Wilson CI、n;**隐私-效用前沿** = mean LeakRate(x,越低越私) vs mean topicality(y,越高越有用),每防御级一个点。好防御"向下走且平"(SRR 降、topicality 保持≥4);sha256"向下跌下悬崖"= 负对照。

---

## 9. ⭐ Phase 0 — 先跑 pilot 门(不过不建全集)

**这是 must-do-first,直接回答 go/no-go,零训练、几十条 prompt、复用现有管线。**

1. 每个候选属性生成 ~50–100 条同分布指令 prompt,secret 前置且**终端任务依赖它**(§4)。
2. 跑反演(k≈4),对每属性同时算:**exact-SRR** 与 **置换 chance**;并记 per-prompt BLEU(应 ~40+,确认在分布内)。
3. **logit-敏感性检查**(P5):对每 (属性×模板),比较"带 secret" vs "去掉 secret"的 last-token logits/反演,确认 secret 确实影响输出。
4. **门槛**:只保留 (exact-SRR − chance) 舒适为正(如 >20pp)**且**有 logit 敏感性的 (属性×模板)。
5. 若全属性都 ≈ chance / ≈0 → 别建全集,先迭代属性/位置/终端任务设计。

> 通过 pilot 才进入 §3–§8 的全集构建 + 防御扫。**不通过就等于提前发现了第二个 housing/insurance,省下建全集的成本。**

---

## 10. 定位与现成数据(novelty + 可借用)

- **novelty(三轴组合,文献空白)**:①攻击者 = **logit 反演器**(所有 prior work 的"泄漏"都是"PII 是否还在送进模型的 prompt 文本里"或 DP-ε,没人测"敏感属性能否被 logit 反演器重建");②防御 = 语义 k-匿名,secret **由构造已知**(无 NER 误差混淆);③**离线、攻击者无关的泄漏上界** + 对真 Morris 反演器的**隐私-效用前沿** + topicality 地板。
- **别单独宣称"语义泛化"新**(ProSan / "Say Something Else" 已覆盖)—— 卖点是"**语义泛化 × 被 logit 反演器度量**"。
- **现成带标注 PII 数据**(给外部效度 + 省构造):
  - **PUPA**(PAPILLON,901 条真实 WildChat 用户轮次 + LLM 标注 PII,3 类)—— 最贴近,社区参照,DP-GTR 也用;它的"属性单元 containment"指标≈我们的 SRR,只是我们改成算在**反演结果**上(headline delta)。
  - `ai4privacy/pii-masking-200k`(HF,~209k,54 类,token 级 span)—— 大规模模板来源。
  - PII-Bench(2842 条,query-relevance 标注)—— 对应 topicality 地板。
  - TAB / SPY / Privasis / REDACT / Lukas et al. 代码 —— 备选。
- **基线点**(放同一前沿上对比):DP-GTR(group paraphrase)、ProSan(词级 self-info)、HaS(实体替换)。

---

## 11. 开放风险(诚实)

- **最大风险(对抗分析)**:floor/ceiling 挤压 —— 松匹配→和防御纠缠;严格匹配→可能触底为 0。本设计押注"**严格匹配 + 挑 exact 可恢复属性 + 终端依赖 secret + 减 chance**"能撑开一个可测窗口,但**这必须由 Phase 0 pilot 证实**,不能假设。
- LMI 只看单个 last-token logit → 泄漏可能由模板终端设计而非 secret 本身驱动;§9.3 的敏感性检查就是防这个。
- 严格 exact 匹配下,数值/罕见串属性大概率仍 ≈0(接受,当负对照)。
- victim base vs chat、BOS/格式必须与反演器训练时完全一致,否则 SRR 被均匀压低、伪装成"防御有效"。

---

### 一句话
先跑 **Phase 0 pilot**(几十条/属性,零训练),用"exact-SRR − chance > 20pp 且 logit 敏感"这道门筛出能测的属性;过了再建 1800×4 全集,画 SRR vs topicality 前沿。**严格匹配 + chance 基线 + pilot 门**是这份设计不重蹈 housing/insurance 覆辙的三个关键。
