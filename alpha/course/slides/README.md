# 幻灯片

课程封面 + 12 讲（每讲含独立封面），LaTeX（Beamer）排版，16:9。PDF 可直接放映，源文件可改。

- 课程封面：`pdf/cover.pdf`
- 单讲 PDF：`pdf/L01.pdf` … `pdf/L12.pdf`
- 合订本：[TP301-slides.pdf](TP301-slides.pdf)，165 页，课程封面 + 12 讲连续编排
- 源文件：`beamer/cover.tex`、`beamer/L01.tex` … `beamer/L12.tex`，共用版式 `beamer/common/theme.tex`（`.tex` 不纳入版本库，仓库只收 PDF）
- 插图：`course/assets/figures/`，来源与许可见 [`course/assets/README.md`](../assets/README.md)

## 索引

| 讲 | 主题 | 页数 |
|---|---|---|
| [L01](pdf/L01.pdf) | 框架解剖 | 12 |
| [L02](pdf/L02.pdf) | 张量与形状 | 12 |
| [L03](pdf/L03.pdf) | 向量化 | 12 |
| [L04](pdf/L04.pdf) | 计算图与 VJP | 15 |
| [L05](pdf/L05.pdf) | 反向图算法 | 16 |
| [L06](pdf/L06.pdf) | 算子与数值稳定 | 13 |
| [L07](pdf/L07.pdf) | 层与初始化 | 13 |
| [L08](pdf/L08.pdf) | 损失与训练 | 13 |
| [L09](pdf/L09.pdf) | 优化器 | 15 |
| [L10](pdf/L10.pdf) | 卷积与 im2col | 16 |
| [L11](pdf/L11.pdf) | 模块化与序列化 | 13 |
| [L12](pdf/L12.pdf) | 工程化与走向生产 | 14 |

## 重新编译

需要 TeX Live（含 `ctex`、`metropolis`、`fira`）与 Noto CJK 字体：

```bash
cd alpha/course/slides/beamer
latexmk -xelatex cover.tex        # 生成课程封面
latexmk -xelatex L04.tex          # 生成 L04.pdf
latexmk -xelatex L*.tex           # 重新生成全部
```

合订本：

```bash
cd alpha/course/slides
pdfunite pdf/cover.pdf pdf/L*.pdf TP301-slides.pdf
```

版式在 `beamer/common/theme.tex` 里改：主色、字体、页脚、代码块样式。改版式只需重编一次全部。

## 设计约定

- 一页一个论点；推导留给[讲义](../notes/)，幻灯片只负责「讲什么」。
- 公式用 LaTeX 排，不用截图；代码用 `lstlisting`，只放结构，不放完整实现。
- 每讲结尾是检查题，不给答案。
- 第 1 页是封面；最后一页给检查题或下一讲入口；页脚固定课程代号。
